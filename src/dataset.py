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
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    drive_dir = None
    for candidate in (
        os.path.join(base_dir, "DRIVE"),
        os.path.join(os.path.dirname(base_dir), "DRIVE"),
        os.path.join(os.getcwd(), "DRIVE"),
    ):
        if os.path.isdir(candidate):
            drive_dir = candidate
            break
    if drive_dir is None:
        raise FileNotFoundError("Dossier DRIVE introuvable (cherché dans le projet, son parent et le dossier courant).")

    files = sorted(f for f in os.listdir(os.path.join(drive_dir, "data", "training")) if f.lower().endswith(".png"))
    train = []
    
    for file in files:
        # TODO 1.1.Q1 Chargez les arrays `image`, `label` et `mask`:
        image = imread(os.path.join(drive_dir, "data", "training", file))
        label = imread(os.path.join(drive_dir, "label", "training", file)).astype(bool)
        mask = imread(os.path.join(drive_dir, "mask", "training", file)).astype(bool)

        sample = Sample(name=file, image=image, label=label, mask=mask)
        train.append(sample)
        
    files = sorted(f for f in os.listdir(os.path.join(drive_dir, "data", "test")) if f.lower().endswith(".png"))
    test = []
    # TODO 1.1.Q1 De la même manière, chargez les images de test.
    for file in files:
        # TODO 1.1.Q1 Chargez les arrays `image`, `label` et `mask`:
        image = imread(os.path.join(drive_dir, "data", "test", file))
        label = imread(os.path.join(drive_dir, "label", "test", file)).astype(bool)
        mask = imread(os.path.join(drive_dir, "mask", "test", file)).astype(bool)
        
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
