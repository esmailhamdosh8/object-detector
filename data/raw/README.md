# Put the dataset here

Download **Car Object Detection** from Kaggle (author: sshikamaru):
https://www.kaggle.com/datasets/sshikamaru/car-object-detection

Unzip it inside this folder, keeping its own folder layout, so the paths are:

    data/raw/data/training_images/*.jpg
    data/raw/data/train_solution_bounding_boxes (1).csv

The CSV has the columns `image, xmin, ymin, xmax, ymax` (pixels, top-left origin). An image with
several cars has several rows. The `testing_images` folder has no labels, so it is not used.
Nothing needs to be edited by hand.

Check the dataset page for its license before publishing the model or the images.
