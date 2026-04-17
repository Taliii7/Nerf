import numpy as np 

import matplotlib.pyplot as plt



print("************Ouverture du dataset *************")


data = np.load("wano_data.npz")

#print(dir(data))
files = data.files
#files  = [images, poses, focal]
images = data['images']


print("$$$$$$$$$$$$$ INFO IMAGES $$$$$$$$$$$$$$$")
#taille du jet de données (images)
print("Taille:", len (data['images']))
#dimensions des images
print( "Dimensions : ", data['images'].shape)


#Affichage d'une première valeur 

print(" Exemple d'une donnée : ",data["images"][0])


# J'ai 106 images, chacune de ces images sont de dimension 100*100 et avec 3 canalles (car rgb)




# Ok ici on a les matrices de trnasformations de position des images par rapport à la camera.
print("$$$$$$$$$$$$$ INFO POSES $$$$$$$$$$$$$$$")
#taille du jet de données (poses)
print("Taille:", len (data['poses']))
#dimensions des positions
print( "Dimensions : ", data['poses'].shape)


#Affichage d'une première valeur 

print(" Exemple d'une donnée : ",data["poses"][0])




# Ok ici on a les matrices de trnasformations de position des images par rapport à la camera.
print("$$$$$$$$$$$$$ INFO focal $$$$$$$$$$$$$$$")


# la focal est ici un scalaire representant la distance entre la camera et l'objet, la fo cal est unifirme. sur toutes les images.
print(data['focal']) #  ~ 138.889


i=50
print(f"************** Affichage image {i}***********************$")


print(f" Test Image {i}")
print("Shape:", images[i].shape)
print( "type:", images[i].dtype)
print("min:", images[i].min())
print(" max:", images[i].max())


plt.imshow(images[i])
plt.show()