import os
import numpy as np
from PIL import Image, ImageEnhance

def augment_image(image_path):
    image = Image.open(image_path)
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(np.random.uniform(0.8, 1.2))
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(np.random.uniform(0.8, 1.2))
    return image

def process_images(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(".jpg"):
            file_path = os.path.join(input_dir, filename)
            parts = filename.split("_")
            mineral = parts[0]
            num = parts[1].split(".")[0]
            new_filename = f"{mineral}_{int(num) + 20}.jpg"
            output_file = os.path.join(output_dir, new_filename)
            
            augmented_image = augment_image(file_path)
            augmented_image.save(output_file)
            print(f"Processed {filename} -> {output_file}")

if __name__ == "__main__":
    input_directory = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mineral_classification_data/images")
    output_directory = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mineral_classification_data/images")
    
    process_images(input_directory, output_directory)