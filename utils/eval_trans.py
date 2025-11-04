import numpy as np
import torch
from utils.face_z_align_util import rotation_6d_to_matrix, matrix_to_axis_angle
from .smplx2joints import process_smplx_data
import os
import argparse
import copy
from utils.smplx import smplx
from utils import bvh, quat
from utils.face_z_align_util import *
import scipy.ndimage as ndimage

bvh_joints = [
    'Hips',          # Pelvis
    'LeftUpLeg',     # Left_hip
    'RightUpLeg',    # Right_hip
    'Spine',         # Spine1
    'LeftLeg',       # Left_knee
    'RightLeg',      # Right_knee
    'Spine1',        # Spine2
    'LeftFoot',      # Left_ankle
    'RightFoot',     # Right_ankle
    'Spine2',        # Spine3
    'LeftToe',       # Left_foot
    'RightToe',      # Right_foot
    'Neck',          # Neck
    'LeftShoulder',  # Left_collar
    'RightShoulder', # Right_collar
    'Head',          # Head
    'LeftArm',       # Left_shoulder
    'RightArm',      # Right_shoulder
    'LeftForeArm',   # Left_elbow
    'RightForeArm',  # Right_elbow
    'LeftHand',      # Left_wrist
    'RightHand',     # Right_wrist
]

name_to_index = {name: index for index, name in enumerate(bvh_joints)}

def findAllFile(base):
    file_path = []
    for root, ds, fs in os.walk(base, followlinks=True):
        for f in fs:
            fullname = os.path.join(root, f)
            file_path.append(fullname)
    return file_path

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="body_models/human_model_files")
    parser.add_argument("--model_type", type=str, default="smpl", choices=["smpl", "smplx"])
    parser.add_argument("--gender", type=str, default="NEUTRAL", choices=["MALE", "FEMALE", "NEUTRAL"])
    parser.add_argument("--num_betas", type=int, default=10, choices=[10, 300])
    parser.add_argument("--poses", type=str, default="./output/Representation_272")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--output", type=str, default="./output/Representation_272")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--is_folder", action="store_true")
    return parser.parse_args()

def rot_yaw(yaw):
    cs = np.cos(yaw)
    sn = np.sin(yaw)
    return np.array([[cs,0,sn],[0,1,0],[-sn,0,cs]])

def foot_detect(global_positions, thres):
    """
        derived from https://github.com/orangeduck/Motion-Matching/blob/37df18afc44e8acca3af5e85dff96effa6a34b03/resources/generate_database.py#L160
    """
    left_foot = 10
    right_foot = 11
    global_velocities = global_positions[1:] - global_positions[:-1]
    contact_velocities = np.sqrt(np.sum(global_velocities[:, np.array([left_foot, right_foot])]**2, axis=-1))
    contacts = contact_velocities < thres
    # Median filter here acts as a kind of "majority vote", and removes
    # small regions  where contact is either active or inactive
    for ci in range(contacts.shape[1]):
        contacts[:,ci] = ndimage.median_filter(
            contacts[:,ci], 
            size=6, 
            mode='nearest')
    return contacts

def mirror_rot_trans(lrot, trans, names, parents):
    joints_mirror = np.array([(
        names.index("Left"+n[5:]) if n.startswith("Right") else (
        names.index("Right"+n[4:]) if n.startswith("Left") else 
        names.index(n))) for n in names])

    mirror_pos = np.array([-1, 1, 1])
    mirror_rot = np.array([1, 1, -1, -1])
    grot = quat.fk_rot(lrot, parents)
    trans_mirror = mirror_pos * trans
    grot_mirror = mirror_rot * grot[:,joints_mirror]
    
    return quat.ik_rot(grot_mirror, parents), trans_mirror

def accumulate_rotations(relative_rotations):
    R_total = [relative_rotations[0]]
    for R_rel in relative_rotations[1:]:
        R_total.append(np.matmul(R_rel, R_total[-1]))
    return np.array(R_total)

def smpl85_2_smpl322(smpl_85_data):
    result = np.concatenate((smpl_85_data[:,:66], np.zeros((smpl_85_data.shape[0], 90)), np.zeros((smpl_85_data.shape[0], 3)), np.zeros((smpl_85_data.shape[0], 50)), np.zeros((smpl_85_data.shape[0], 100)), smpl_85_data[:,72:72+3], smpl_85_data[:,75:]), axis=-1)
    return result

def recover_from_local_position(final_x, njoint):

    if final_x.ndim == 3:
        bs, nfrm, _ = final_x.shape
        is_batched = True
    else:
        nfrm, _ = final_x.shape
        bs = 1
        is_batched = False
        final_x = final_x.reshape(1, *final_x.shape)

    
    positions_no_heading = final_x[:,:,8:8+3*njoint].reshape(bs, nfrm, njoint, 3) 
    velocities_root_xy_no_heading = final_x[:,:,:2] 
    global_heading_diff_rot = final_x[:,:,2:8] 

   
    positions_with_heading = []
    for b in range(bs):
        
        global_heading_rot = accumulate_rotations(rotation_6d_to_matrix(global_heading_diff_rot[b]).numpy())
        inv_global_heading_rot = np.transpose(global_heading_rot, (0, 2, 1))
        
        
        curr_pos_with_heading = np.matmul(np.repeat(inv_global_heading_rot[:, None,:, :], njoint, axis=1), 
                                        positions_no_heading[b][...,None]).squeeze(-1)

        
        velocities_root_xyz_no_heading = np.zeros((velocities_root_xy_no_heading[b].shape[0], 3))
        velocities_root_xyz_no_heading[:, 0] = velocities_root_xy_no_heading[b, :, 0]
        velocities_root_xyz_no_heading[:, 2] = velocities_root_xy_no_heading[b, :, 1]
        velocities_root_xyz_no_heading[1:, :] = np.matmul(inv_global_heading_rot[:-1], 
                                                         velocities_root_xyz_no_heading[1:, :,None]).squeeze(-1)

        root_translation = np.cumsum(velocities_root_xyz_no_heading, axis=0)

        
        curr_pos_with_heading[:, :, 0] += root_translation[:, 0:1]
        curr_pos_with_heading[:, :, 2] += root_translation[:, 2:]
        
        positions_with_heading.append(curr_pos_with_heading)

    positions_with_heading = np.stack(positions_with_heading, axis=0)

    if not is_batched:
        positions_with_heading = positions_with_heading.squeeze(0)

    return positions_with_heading

def rotations272_to_smpl(final_x, njoint):
    nfrm, _ = final_x.shape
    rotations_matrix = rotation_6d_to_matrix(torch.from_numpy(final_x[:,8+6*njoint:8+12*njoint]).reshape(nfrm, -1, 6)).numpy()
    global_heading_diff_rot = final_x[:,2:8]
    velocities_root_xy_no_heading = final_x[:,:2]
    positions_no_heading = final_x[:, 8:8+3*njoint].reshape(nfrm, -1, 3)
    height = positions_no_heading[:, 0, 1]

    global_heading_rot = accumulate_rotations(rotation_6d_to_matrix(torch.from_numpy(global_heading_diff_rot)).numpy())
    inv_global_heading_rot = np.transpose(global_heading_rot, (0, 2, 1))
    # recover root rotation
    rotations_matrix[:,0,...] = np.matmul(inv_global_heading_rot, rotations_matrix[:,0,...])
    
    velocities_root_xyz_no_heading = np.zeros((velocities_root_xy_no_heading.shape[0], 3))
    velocities_root_xyz_no_heading[:, 0] = velocities_root_xy_no_heading[:, 0]
    velocities_root_xyz_no_heading[:, 2] = velocities_root_xy_no_heading[:, 1]
    velocities_root_xyz_no_heading[1:, :] = np.matmul(inv_global_heading_rot[:-1], velocities_root_xyz_no_heading[1:, :,None]).squeeze(-1)

    root_translation = np.cumsum(velocities_root_xyz_no_heading, axis=0)
    root_translation[:, 1] = height
    smpl_85 = rotations_matrix_to_smpl85(rotations_matrix, root_translation)

    if len(smpl_85.shape) == 3:
       smpl_85 = np.squeeze(smpl_85, axis=0)
    
    return smpl_85

def smpl2bvh(model_path="body_models/human_model_files", poses=None, output="./output/Representation_272",
             model_type="smpl", gender="MALE", num_betas=10, fps=60) -> None:
    """Save bvh file created by smpl parameters.

    Args:
        model_path (str): Path to smpl models.
        poses (str): Path to npz or pkl file.
        output (str): Where to save bvh.
        model_type (str, optional): I prepared "smpl" only. Defaults to "smpl".
        gender (str, optional): Gender Information. Defaults to "MALE".
        num_betas (int, optional): How many pca parameters to use in SMPL. Defaults to 10.
        fps (int, optional): Frame per second. Defaults to 30.
    """

    names = [
        'Hips',          # Pelvis
        'LeftUpLeg',     # Left_hip
        'RightUpLeg',    # Right_hip
        'Spine',         # Spine1
        'LeftLeg',       # Left_knee
        'RightLeg',      # Right_knee
        'Spine1',        # Spine2
        'LeftFoot',      # Left_ankle
        'RightFoot',     # Right_ankle
        'Spine2',        # Spine3
        'LeftToe',       # Left_foot
        'RightToe',      # Right_foot
        'Neck',          # Neck
        'LeftShoulder',  # Left_collar
        'RightShoulder', # Right_collar
        'Head',          # Head
        'LeftArm',       # Left_shoulder
        'RightArm',      # Right_shoulder
        'LeftForeArm',   # Left_elbow
        'RightForeArm',  # Right_elbow
        'LeftHand',      # Left_wrist
        'RightHand',     # Right_wrist
        'LeftHand',      # Left_palm (same as wrist in Mixamo)
        'RightHand'      # Right_palm (same as wrist)
    ]
    
    model = smplx.create(model_path=model_path, 
                        model_type=model_type,
                        gender=gender, 
                        batch_size=1)
    
    parents = model.parents.detach().cpu().numpy()
    # You can define betas like this.(default betas are 0 at all.)
    rest = model()
    rest_pose = rest.joints.detach().cpu().numpy().squeeze()[:24,:]
    
    root_offset = rest_pose[0]
    offsets = rest_pose - rest_pose[parents]
    offsets[0] = root_offset
    offsets *= 1
    assert poses.shape[-1] == 85
    
    rots = poses[:, :72].reshape(-1, 24, 3)
    trans = poses[:, 72:75]
    
    # # to quaternion
    rots = axis_angle_to_quaternion(torch.from_numpy(rots)).numpy()
    order = "zyx"
    pos = offsets[None].repeat(len(rots), axis=0)
    positions = pos.copy()
    positions[:,0] += trans
    # put positions on floor
    euler = quat.to_euler(rots, order=order)
    rotations = np.degrees(euler)
    
    bvh_data ={
        "rotations": rotations,
        "positions": positions,
        "offsets": offsets,
        "parents": parents,
        "names": names,
        "order": order,
        "frametime": 1 / fps,
    }
    
    if not output.endswith(".bvh"):
        output = output + ".bvh"
    
    os.makedirs(os.path.dirname(output), exist_ok=True)
    bvh.save(output, bvh_data)
    return bvh_data

def bvh2smpl(bvh_path:str, model_path="body_models/human_model_files", model_type="smpl", gender="MALE"):
    """Convert BVH file to SMPL poses (inverse of smpl2bvh).
    
    This function reverses the process done in smpl2bvh:
    1. smpl2bvh: axis-angle -> quaternion -> euler (degrees) -> BVH
    2. bvh2smpl: BVH -> euler (degrees) -> quaternion -> axis-angle
    
    Args:
        bvh_path (str): Path to BVH file to load.
        model_path (str): Path to smpl models.
        model_type (str, optional): Model type. Defaults to "smpl".
        gender (str, optional): Gender Information. Defaults to "MALE".
    
    Returns:
        numpy.ndarray: SMPL poses array of shape (num_frames, 85)
    """
    
    # Load BVH data (rotations are euler angles in degrees, order typically "zyx")
    bvh_data = bvh.load(bvh_path)

    # Change the order of joints in loaded_data to match the order in bvh_data
    new_loc = [name_to_index[name] for name in bvh_data['names']]
    new_rots = np.zeros_like(bvh_data['rotations'])
    flag_left = False
    flag_right = False
    for i in range(len(bvh_data['names'])):
        if bvh_data['names'][i] == 'LeftHand':
            if not flag_left:
                flag_left = True
                new_rots[:, new_loc[i]] = bvh_data['rotations'][:, i]
            else:
                continue
        
        if bvh_data['names'][i] == 'RightHand':
            if not flag_right:
                flag_right = True
                new_rots[:, new_loc[i]] = bvh_data['rotations'][:, i]
            else:
                continue

        new_rots[:, new_loc[i]] = bvh_data['rotations'][:, i]
        
    rotations = new_rots  # Shape: (num_frames, num_joints, 3), Euler angles in degrees
    
    positions = bvh_data["positions"]   # Shape: (num_frames, num_joints, 3)
    order = bvh_data["order"]           # Rotation order, e.g., "zyx"
    offsets = bvh_data["offsets"]       # Shape: (num_joints, 3)
    
    # Step 1: Convert euler angles from degrees to radians
    rotations_rad = np.radians(rotations)
    
    # Step 2: Convert euler angles to quaternions (reversing quat.to_euler from smpl2bvh)
    rots_quat = quat.from_euler(rotations_rad, order=order)
    
    # Step 3: Convert quaternions to axis-angle (reversing axis_angle_to_quaternion from smpl2bvh)
    rots_axis_angle = quaternion_to_axis_angle(torch.from_numpy(rots_quat)).numpy()
    
    # Step 4: Extract translation from root position
    # In smpl2bvh, we did: positions[:,0] += trans
    # So to reverse: trans = positions[:,0] - offsets[0]
    trans = positions[:, 0, :] - offsets[0]
    
    # Step 5: Reshape axis-angle to (num_frames, 72) - 24 joints × 3
    rots_flat = rots_axis_angle.reshape(rots_axis_angle.shape[0], -1)
    
    # Step 6: Combine into SMPL 85 format: [72 rot params, 3 trans, 10 zeros for hands/shape]
    smpl_85 = np.concatenate([
        rots_flat,                              # 72 dimensions (24 joints × 3)
        trans,                                  # 3 dimensions (root translation)
        np.zeros((rots_flat.shape[0], 10))    # 10 dimensions (hand and shape params)
    ], axis=-1)
    
    return smpl_85    

def smpl_to_rotations272(smpl_85):
    smpl_322 = smpl85_2_smpl322(smpl_85)
    _, joints, _, _= process_smplx_data(smpl_322, norm_global_orient=False, transform=False)
    position_data = joints.detach().cpu().numpy()

    position_data = position_data[:, :22, :3]
    nfrm, njoint, _ = position_data.shape
    root_idx = 0

    # get smpl rotations
    rotations_wxyz = expmap_to_quaternion(smpl_85[:, :66].reshape(nfrm, njoint, 3))
    
    rotations_matrix = quaternion_to_matrix_np(rotations_wxyz)  # nframe, njoint, 3, 3

    # put on floor and put root on origin for the first frame
    ori = copy.deepcopy(position_data[0,root_idx]) # first frame root position
    y_min = np.min(position_data[:,:,1])
    ori[1] = y_min
    position_data = position_data - ori
    velocities_root = position_data[1:,root_idx,:] - position_data[:-1,root_idx,:]

    # smpl unit is m and 0.15 is given as cm, may need to change depending on the datasets
    contacts = foot_detect(position_data, 0.15/100)
    
    # calculate local position, all frames on xz origin
    position_data[:,:,0] -= position_data[:,0:1,0]
    position_data[:,:,2] -= position_data[:,0:1,2]

    # calculate heading
    global_heading = - np.arctan2(rotations_matrix[:,root_idx,0,2], rotations_matrix[:, root_idx, 2,2])
    global_heading_rot = np.array([rot_yaw(x) for x in global_heading])
    global_heading_diff = global_heading[1:] - global_heading[:-1]
    global_heading_diff_rot = np.array([rot_yaw(x) for x in global_heading_diff])

    # calculate positions no heading
    positions_no_heading = np.matmul(np.repeat(global_heading_rot[:, None,:, :], njoint, axis=1), position_data[...,None]).squeeze(-1)

    # calculate velocity no heading
    velocities_no_heading = positions_no_heading[1:] - positions_no_heading[:-1]

    # calculate root velocity_xz_no_heading
    velocities_root_xy_no_heading = np.matmul(global_heading_rot[:-1], velocities_root[:, :, None]).squeeze()[...,[0,2]]

    # calculate rotations no heading
    rotations_matrix[:,0,...] = np.matmul(global_heading_rot, rotations_matrix[:,0,...]) 

    # concat all
    size_frame = 8+njoint*3+njoint*3+njoint*6
    final_x = np.zeros((nfrm, size_frame))

    # set the first frame of the root rotation to identity
    final_x[0, 2] = 1
    final_x[0, 6] = 1
    try:
        final_x[1:,2:8] = matrix_to_rotation_6d(torch.from_numpy(global_heading_diff_rot)).numpy() # take 6D rotation
    except:
        print("Error in calculating global heading diff rotation")
    final_x[1:,:2] = velocities_root_xy_no_heading 
    final_x[:,8:8+3*njoint] = np.reshape(positions_no_heading, (nfrm,-1))
    final_x[1:,8+3*njoint:8+6*njoint] = np.reshape(velocities_no_heading, (nfrm-1,-1))
    final_x[:,8+6*njoint:8+12*njoint] = np.reshape(rotations_matrix[..., :, :2, :], (nfrm,-1)) # take 6D rotation
    return final_x

def rotations_matrix_to_smpl85(rotations_matrix, translation):
    nfrm, njoint, _, _ = rotations_matrix.shape
    axis_angle = matrix_to_axis_angle(torch.from_numpy(rotations_matrix)).numpy().reshape(nfrm, -1)
    smpl_85 = np.concatenate([axis_angle, np.zeros((nfrm, 6)), translation, np.zeros((nfrm, 10))], axis=-1)
    return smpl_85
