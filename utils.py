import torch
import numpy as np 
def deviceChoice():
    # On prend le meilleur device possible, cuda (gpu de la fac) > mps (gpu metal de nos mac) > cpu 
    if torch.cuda.is_available():
        print("Super ! Le GPU NVIDIA du serveur est activé !")
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        print("Le GPU du Mac M1 (MPS) est activé.")
        device = torch.device("mps")
    else:
        print("Attention, on tourne sur le CPU.")
        device = torch.device("cpu")
    return device



# Ces fonctions mathématiques génèrent des matrices de rotation et de translation pour placer notre caméra exactement où on veut dans l'espace 3D.

def pose_spherical(theta, phi, radius):
    trans_t = lambda t: np.array([[1,0,0,0], [0,1,0,0], [0,0,1,t], [0,0,0,1]], dtype=float)
    rot_phi = lambda phi: np.array([[1,0,0,0], [0,np.cos(phi),-np.sin(phi),0], [0,np.sin(phi),np.cos(phi),0], [0,0,0,1]], dtype=float)
    rot_theta = lambda th: np.array([[np.cos(th),0,-np.sin(th),0], [0,1,0,0], [np.sin(th),0,np.cos(th),0], [0,0,0,1]], dtype=float)

    c2w = trans_t(radius)
    c2w = rot_phi(phi / 180. * np.pi) @ c2w
    c2w = rot_theta(theta / 180. * np.pi) @ c2w
    c2w = np.array([[-1,0,0,0], [0,0,1,0], [0,1,0,0], [0,0,0,1]]) @ c2w
    return c2w