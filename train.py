import torch 
import torchmetrics 
import torch.optim 
import torch.nn as nn
import numpy as np 
import argparse
import matplotlib.pyplot as plt
from model import TinyNerfModel, NerfModel, render_volume
from rays import get_rays,compute_3d_points,  positional_encoding 
from utils import deviceChoice
from tqdm import tqdm



def train_one_epoch(idx, model, device, criterion, optimizer, images, poses, focal, batch_size=4096):
    # on récupère l'image et on l'aplatit (100x100x3 -> 10000x3)
    target_img = torch.from_numpy(images[idx]).float().to(device).reshape(-1, 3)
    
    # onn fait appel à get_rays pour  récupèrer les origines et directions 
    rays_o_np, rays_d_np = get_rays(images[idx], poses[idx], focal)
    
    # on donne ça au GPU et on les aplatit aussi(10000x3), il faut que ce soit au meme format
    rays_o = torch.tensor(rays_o_np, dtype=torch.float32, device=device).reshape(-1, 3)
    rays_d = torch.tensor(rays_d_np, dtype=torch.float32, device=device).reshape(-1, 3)

    #on sélectionne 4096 indices au hasard parmi les 10 000 (batching )
    inds = torch.randperm(target_img.shape[0])[:batch_size]
    
    target_img_batch = target_img[inds]
    rays_o_batch = rays_o[inds]
    rays_d_batch = rays_d[inds]

    # on calcule les points 3D seulement  pour ces  rayons selectionnés 
    pts = compute_3d_points(rays_o_batch, rays_d_batch, device=device)

    # on applique l'encoding positionel ( pour apporter une meilleur distinction /précision sur les pixels collés)
    encoded_pts = positional_encoding(pts, L=10).contiguous()
    raw = model(encoded_pts)

    # rendu volumique 
    z_vals = torch.linspace(2., 6., 64, device=device)
    rgb_rendered = render_volume(raw, z_vals)
    rgb_rendered = rgb_rendered.reshape(-1, 3)
    # on calcul la loss et on remetss à jour les gradients 
    loss = criterion(rgb_rendered, target_img_batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def train(model, device, criterion, optimizer ,images, poses, focal , n_epoch = 10001,output_name="nerf"):
    
    print("Début de l'entraînement sur", device)
    print(f"Sur {n_epoch} epochs.")
    losses = []
    #on veut une image tous les 1/10 ème de temps d'entrainement
    
    for i in tqdm(range(n_epoch), desc="Entraînement NeRF"):
        idx = np.random.randint(images.shape[0])

        loss = train_one_epoch(idx, model, device, criterion, optimizer, images, poses, focal) 

        # Toutes les 1/10ème d'itérations, on fait un rendu complet pour voir l'évolution
        if i % 1000 == 0:
            print(f"\nItération {i} : Loss = {loss:.4f}")
            
            # On fige les gradients pour économiser la mémoire pendant le test
            with torch.no_grad():
                # nn choisit l'image 101 comme point de vue fixe pour nos tests, à rendre plus global pour d'autres dataset
                test_rays_o_np, test_rays_d_np = get_rays(images[101], poses[101], focal)
                
                # Pas de batching ici,on veut calculer l'image entière
                test_rays_o = torch.tensor(test_rays_o_np, dtype=torch.float32, device=device)
                test_rays_d = torch.tensor(test_rays_d_np, dtype=torch.float32, device=device)
                
                test_pts = compute_3d_points(test_rays_o, test_rays_d, device=device)
                test_encoded = positional_encoding(test_pts, L=10).contiguous()
                
                test_raw = model(test_encoded)
                test_z_vals = torch.linspace(2., 6., 64, device=device)
                test_rgb_rendered = render_volume(test_raw, test_z_vals)
                
                # on sauvegarde
                img_to_save = test_rgb_rendered.cpu().numpy()
                plt.imsave(f"{model.name}_test_render_{i}.png", img_to_save)

    print("\nEntraînement terminé ! Sauvegarde du model en cours...")
    torch.save(model.state_dict(), f"{output_name}.pth")
    print(f"Modèle sauvegardé avec succès sous '{output_name}.pth' ! ")



def main(): 

    parser = argparse.ArgumentParser(description="Script pour paramétriser l'entrainement du model Nerf")
    #entrée / sortie
    parser.add_argument("--data", type=str, default="cytoDArk_split", help="Le dossier racine")
    parser.add_argument("--output_name", type=str, default="nerf", help="Le nom de fichier pth de sortie")

    #choix du model 
    parser.add_argument("--type_model", type=int, default=0, help="0 pour Tiny, 1 Pour Big")

    #les paramètres du modèle 
    parser.add_argument("--dim_entree", type=int, default=0, help="La dimension d'entrée du model de base")
    parser.add_argument("--dim_cachee", type=int, default=0, help="La dimension des couches couches cachees ( 128 pour Tiny et 256 Big Nerf)")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10000, help="Le nombre d'époques (important à changer, 1000 environ pour tiny Nerf, 50000 pour le big Nerf)" )

    args = parser.parse_args()


    # sécurité en cas de problème de cohérence de paramètres pour les 2 modèles, car tête en l'air
    if( args.type_model==0 and args.dim_cachee> 128): 
        print("la dimension cachee est trop lourde pour le model Tiny")
    elif ( args.type_model==1 and args.dim_cachee <256):
        print("la dimension cachee est trop legerte pour le model Big")
    elif ( args.type_model==0 and args.epochs > 20000):
        print("Le nombre d'épochs est trop grand pour le model Tiny")
    elif ( args.type_model==1 and args.epochs <40000):
        print("Le nombre d'épochs est trop petit pour le model Big ")
    else: 
        print("Les paramètres ont l'air conforme..")
        #marche pour le format du datset tiny nerf mais pas forcement pour les autres, à addpter 
        data = np.load(args.data)
        images = data['images']    # (106, 100, 100, 3)
        poses = data['poses']      # (100, 4, 4) -> Matrices de transformation
        focal = data['focal']      # La focale de la caméra

        #test_img = torch.from_numpy(images[101]).type(torch.float32)
        #est_pose = torch.from_numpy(poses[101]).type(torch.float32)

        # initialisation du modèle et de l'optimiseur
        device =deviceChoice()
        model = TinyNerfModel().to(device) if args.type_model==0 else NerfModel().to(device)
        print(f"Model : {model.name} chargé..")
        output_name= args.output_name 
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.MSELoss()         #fonction de perte
        n_epoch = args.epochs +1
        train(model, device, criterion, optimizer ,images, poses, focal, n_epoch=n_epoch, output_name=output_name)



if __name__=='__main__':
    main()

