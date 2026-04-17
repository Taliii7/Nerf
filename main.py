import numpy as np 

from utils import deviceChoice
from render_video import render_360_video
from model import TinyNerfModel, NerfModel


def main():
        #plus tard, mettre les liens en argparse
        device = deviceChoice()
        data = np.load("dataset/tiny_nerf_data.npz")
        model = TinyNerfModel().to(device)
        render_360_video(data,model,"modele_tiny_nerf.pth", device)


if __name__ == '__main__':
    main()