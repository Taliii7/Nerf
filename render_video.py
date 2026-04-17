import torch
import numpy as np
import argparse
from PIL import Image
from tqdm import tqdm
from model import TinyNerfModel, render_volume
from rays import get_rays, compute_3d_points, positional_encoding
from utils import deviceChoice, pose_spherical



def render_360_video(data,model,model_path,device):
    print(f"Création de la vidéo sur : {device}")

    focal = data['focal']
    image_shape = data['images'][0].shape # on suppose que les images ont toutes les mêmes dimensions de départs
    
    print("Chargement des poids du modèle...")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval() #on met le modèle en mode test pour egagner en rapidité en trenant plus en compte les gradients de l'arbre

    #on prépare les 40 angles
    frames = []
    # On fait tourner la caméra de 0 à 360 degrés, avec une élévation de -30 (vue plongeante) et un rayon de 4.0
    angles = np.linspace(0, 360, 40, endpoint=False)
    
    # on cree une image fnoire juste pour avoir les dimensions 100x100  pour la fonction get_rays
    dummy_image = np.zeros(image_shape)

    print("Tournage en cours... 🎥")
    with torch.no_grad():
        for angle in tqdm(angles, desc="Rendu des frames"):
            # Générer la position de la caméra
            pose = pose_spherical(angle, -30.0, 4.0)
            
            # Lancer de rayons
            rays_o_np, rays_d_np = get_rays(dummy_image, pose, focal)
            rays_o = torch.tensor(rays_o_np,dtype=torch.float32,device=device)
            rays_d = torch.tensor(rays_d_np,dtype=torch.float32, device=device)
            
            #calcul des points et encodage
            pts = compute_3d_points(rays_o,rays_d,device=device)
            encoded_pts = positional_encoding(pts,L=10).contiguous()
            
            raw = model(encoded_pts)
            z_vals = torch.linspace(2., 6., 64,device=device)
            rgb_rendered = render_volume(raw, z_vals)
            
            # Récupérer l'image, la formater pour Pillow (valeurs entre 0 et 255)
            img_np= rgb_rendered.cpu().numpy()
            img_np= np.clip(img_np * 255, 0, 255).astype(np.uint8)
            frames.append(Image.fromarray(img_np))

    # On produit un gif avec les différentes photos prises dans les 40 angles
    print("Montage vidéo en cours...")
    frames[0].save('bulldozer_360.gif',
                   save_all=True,
                   append_images=frames[1:],
                   optimize=False,
                   duration=100, # 100 ms par frame (10 images/seconde)
                   loop=0)
    print("Fichier 'bulldozer_360.gif' généré ")


