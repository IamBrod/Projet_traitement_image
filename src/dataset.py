import os
from dataclasses import dataclass

import numpy as np
from matplotlib.pyplot import imread, imshow, figure

@dataclass
class Sample:
    name: str
    image: np.ndarray
    label: np.ndarray
    mask: np.ndarray



def load_dataset(): # -> tuple[list[Sample], list[Sample]]:
    """Charge les images des ensembles d'entrainement et de test dans 2 listes d'objets de classe Sample. Pour chaque
    échantillon, il faut créer un objet de classe Sample contenant les propriétés "name", "image", "label" et "mask".
    N'oubliez pas de stocker l'objet sample à chaque itération de la boucle for.

    On pourra accéder à la première image du dataset d'entrainement avec :
    >>> train[0].image .
    """
    files = sorted(os.listdir(r"..\DRIVE/data/training/"))
    train = []
    
    for file in files:
        # TODO 1.1.Q1 Chargez les arrays `image`, `label` et `mask`:
        image = imread(fr"..\DRIVE\data\training\{file}")
        label = imread(fr"..\DRIVE\label\training\{file}").astype(bool)
        mask = imread(fr"..\DRIVE\mask\training\{file}").astype(bool)

        sample = Sample(name=file, image=image, label=label, mask=mask)
        train.append(sample)
        
    files = sorted(os.listdir(r"../DRIVE/data/test/"))
    test = []
    # TODO 1.1.Q1 De la même manière, chargez les images de test.
    for file in files:
        # TODO 1.1.Q1 Chargez les arrays `image`, `label` et `mask`:
        image = imread(fr"..\DRIVE\data\test\{file}")
        label = imread(fr"..\DRIVE\label\test\{file}").astype(bool)
        mask = imread(fr"..\DRIVE\mask\test\{file}").astype(bool)
        
        sample = Sample(name=file, image=image, label=label, mask=mask)
        test.append(sample)
    return train, test


train, test = load_dataset()

print(train[0].name)
figure()
imshow(train[0].image)
figure()
imshow(train[0].label)
figure()
imshow(train[0].mask)
