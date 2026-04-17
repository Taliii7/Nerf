import glob
from PIL import Image

def creer_timelapse():
    print("Recherche des images...")
    # On récupère tous les fichiers qui commencent par Nerf_test_render_ et finissent par .png
    fichiers = glob.glob("Nerf_test_render_*.png")
    
    if not fichiers:
        print("Aucune image trouvée !")
        return

    # ÉTAPE CRUCIALE : Trier les fichiers par ordre numérique (itération)
    # Sinon l'itération 10000 arriverait avant 2000 (tri alphabétique)
    fichiers = sorted(fichiers, key=lambda x: int(x.split('_')[-1].split('.')[0]))

    print(f"{len(fichiers)} images trouvées. Création du GIF en cours...")
    
    # On ouvre toutes les images
    frames = [Image.open(f) for f in fichiers]

    # On sauvegarde le tout en un seul fichier GIF
    nom_sortie = "evolution_apprentissage.gif"
    frames[0].save(
        nom_sortie,
        format='GIF',
        append_images=frames[1:],
        save_all=True,
        duration=300, # Durée d'affichage de chaque image en millisecondes (300 = 3 images/seconde)
        loop=0        # 0 = boucle infinie
    )
    
    print(f"Succès ! Animation sauvegardée sous : {nom_sortie}")

if __name__ == "__main__":
    creer_timelapse()

