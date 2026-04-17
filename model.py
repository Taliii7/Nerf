import torch
import torch.nn as nn
import torch.nn.functional as F
from rays import *



# version miniature pour voir si ça fonctionne le vrai papier indique 8 couches de 256 neurones, or ici, on en fait que 4 de 128 neurones
class TinyNerfModel (nn.Module): 
    def __init__(self, dim_entree=63, dim_cachee= 128):
        super(TinyNerfModel, self).__init__()
        self.name ="TinyNerf"
        self.l1 = nn.Linear(dim_entree, dim_cachee)
        self.l2 = nn.Linear(dim_cachee, dim_cachee)
        self.l3 = nn.Linear(dim_cachee, dim_cachee)
        self.relu= nn.ReLU()
        self.l4= nn.Linear( dim_cachee, 4)




    def forward(self, x) :

        x = self.l1(x)
        x= self.relu(x)
        x= self.l2(x)
        x= self.relu(x)
        x = self.l3(x)
        x = self.relu(x)

        # sortie brute on applique pas de fonction d'activation finale ici sur les 4 les neurones de sorties
        x = self.l4(x)
        return x


# note dans le papier, ils utilsient une exp particul!ière pour la densité, mais avant de tester, autant le faire avec une simple relu


# On va tenter d'obtenir les resultats des papiers, en ajoutant un skip connection à la couche 5,6 en plus d'etendre le nombre de couche et leur profondeur (8, 256)
class NerfModel(nn.Module): 
    def __init__(self, dim_entree=63, dim_cachee =256):
        super(NerfModel, self).__init__()
        self.name ="Nerf"
        self.dimEntree = dim_entree
        self.c1= nn.Linear(dim_entree, dim_cachee)
        self.relu = nn.ReLU()
        self.c2= nn.Linear( dim_cachee, dim_cachee)
        self.c3= nn.Linear( dim_cachee, dim_cachee)
        self.c4= nn.Linear( dim_cachee, dim_cachee)
        self.c5= nn.Linear( dim_cachee, dim_cachee)
        self.c6= nn.Linear( dim_cachee, dim_cachee)
        self.c7= nn.Linear( dim_cachee, dim_cachee)
        self.c8 = nn.Linear(dim_cachee, dim_cachee)

        self.sortie = nn.Linear( dim_cachee, 4)

    
    def forward( self ,x):
        #On traverse les 5 premières couches,
        x = self.relu(self.c1(x))
        x = self.relu(self.c2(x))
        x = self.relu(self.c3(x))
        x = self.relu(self.c4(x))
        x = self.relu(self.c5(x))
        # à. partir de là, pour éviter le vanishing gradient, on va redonner l'information x au model

        x = torch.cat([x, self.dimEntree], dim=-1) # on mets -1, car c'est sur la derniere dimension du jeu de données, qui est lié aux embeddings

        x = self.relu(self.c6(x))
        x = self.relu(self.c7(x))
        x = self.relu(self.c8(x))

        x= self.sortie(x) # la couche final
        return x




    


def render_volume(raw_outputs, z_vals):
    # 1. Séparer RGB et Densité
    # On force les couleurs entre 0 et 1 (Sigmoid)
    rgb = torch.sigmoid(raw_outputs[..., :3]) 
    
    # On force la densité à être positive ou nulle (ReLU) car l'antimatière n'existe pas ici !
    sigma = F.relu(raw_outputs[..., 3])
    
    # 2. Calculer la distance entre chaque point (delta)
    # distance = point_suivant - point_actuel
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    # On ajoute une distance infinie pour le tout dernier point du rayon (on triche quoi)
    dists = torch.cat([dists, torch.tensor([1e10]).expand(dists[..., :1].shape)], dim=-1) #Le dernier point du rayon n'est pas juste un point, il représente tout ce qui existe de ce point jusqu'a loiiiiin
    
    # 3. Calculer l'opacité (Alpha)
    # formule du papier  1 - exp(-densité * distance)
    alpha = 1.0 - torch.exp(-sigma * dists)
    
    # 4. Calculer la Transmittance (La lumière qui survit)
    # On multiplie les probabilités de transparence (1 - alpha) des points précédents
    transparence = 1.0 - alpha + 1e-10 # le epsilon pour éviter les bugs de division
    transmittance = torch.cumprod(transparence, dim=-1)
    
    # Le premier point a toujours une transmittance de 1 (rien n'est devant lui)
    transmittance = torch.cat([torch.ones_like(transmittance[..., :1]), transmittance[..., :-1]], dim=-1) 
    
    # 5. Calculer le poids final de chaque point (Poids = Opacité * Transmittance)
    weights = alpha * transmittance
    
    # 6. Écraser les 64 points en 1 seul pixel (Somme des Poids * Couleurs)
    # On ajoute un 'None' pour aligner les dimensions lors de la multiplication
    pixel_colors = torch.sum(weights[..., None] * rgb, dim=-2)
    
    return pixel_colors


def test(pt_encoded): 
    points_tensor = torch.from_numpy(pt_encoded).type(torch.float32)
    model = TinyNerfModel (63, 128)
    pred = model(points_tensor)

    print("Prediction :", pred)






if __name__=='__main__':
    data = np.load("dataset/tiny_nerf_data.npz")
    images= data['images']
    poses = data['poses']
    focal = data['focal']
    rays_o, rays_d = get_rays(images[0],poses[0],focal)
    points_3d = compute_3d_points(rays_o, rays_d,N_samples=64)
    encoded_point = positional_encoding(points_3d,L=10)

    test(encoded_point)


