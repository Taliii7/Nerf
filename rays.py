import torch
import numpy as np

def get_rays(image, pose, f):
    H, W = image.shape[0], image.shape[1]
    o = pose[:3, 3]
    rotation = pose[:3, :3]

    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
    x = (i - W / 2) / f
    y = -(j - H / 2) / f
    z = np.ones_like(x) * -1

    dirs = np.stack([x, y, z], axis=-1)
    rays_d = dirs @ rotation.T
    rays_o = np.broadcast_to(o, rays_d.shape).copy()

    return rays_o, rays_d

def compute_3d_points(rays_o, rays_d, near=2.0, far=6.0, N_samples=64, device='cpu'):
    #tout en torch, directement sur GPU
    rays_o = torch.tensor(rays_o, dtype=torch.float32, device=device)
    rays_d = torch.tensor(rays_d, dtype=torch.float32, device=device)
    
    t_vals = torch.linspace(near, far, N_samples, device=device)
    
    pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[None, None, :, None]
    return pts  # (H, W, N_samples, 3) — déjà sur GPU

def positional_encoding(x, L=10):
    # x est maintenant un tensor torch sur GPU
    encoded = [x]
    for i in range(L):
        exp = 2 ** i
        encoded.append(torch.sin(exp * x))
        encoded.append(torch.cos(exp * x))
    return torch.cat(encoded, dim=-1)  # reste sur GPU




if __name__== "__main__":
    
    print("************Ouverture du dataset *************")
    data = np.load("dataset/tiny_nerf_data.npz")


    images= data['images']
    poses = data['poses']
    focal = data['focal']



    #print(poses[0].shape)




    print("\n********TEST***********\n")

    print("dfvdfbvdfvdfv",data['images'][0].shape)
    rays_o, rays_d = get_rays(images[0], poses[0], focal)

    print("Dimensions Origines :", rays_o.shape) # Doit être (100, 100, 3)
    print("Dimensions Directions :", rays_d.shape) # Doit être (100, 100, 3)

    # Vérification logique :
    print("Origines identiques ? :", np.allclose(rays_o[0, 0], rays_o[50, 50])) # Doit être True (même caméra)
    print("Directions différentes ? :", not np.allclose(rays_d[0, 0], rays_d[50, 50])) # Doit être True (pixels différents)


    # on génère les points le long du vecteur ( le rayon quoi)
    points_3d = compute_3d_points(rays_o, rays_d)

    # Test des dimensions
    print("Dimensions des points 3D :", points_3d.shape)

    pt = positional_encoding(points_3d, 10)
    print(pt.shape)

