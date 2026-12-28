import os
import numpy as np
import pandas as pd

def add_gaussian_noise(y_values, mean=0, std_dev=0.01):
    noise = np.random.normal(mean, std_dev, size=len(y_values))
    return y_values + noise

def process_spectral_data(input_dir, output_dir, noise_std=0.01):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(".csv"):
            file_path = os.path.join(input_dir, filename)
            df = pd.read_csv(file_path)
            
            if df.shape[1] < 2:
                print(f"Skipping {filename}: not enough columns.")
                continue
            
            df.iloc[:, 1] = add_gaussian_noise(df.iloc[:, 1], std_dev=noise_std)
            
            mineral, num, _ = filename.split("_")
            new_filename = f"{mineral}_{int(num) + 20}_raman.csv"
            output_file = os.path.join(output_dir, new_filename)
            df.to_csv(output_file, index=False)
            print(f"Processed {filename} -> {output_file}")

if __name__ == "__main__":
    input_directory = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mineral_classification_data/raman_spectra")
    output_directory = os.path.join(os.path.dirname(os.path.realpath(__file__)), "mineral_classification_data/raman_spectra")
    noise_std_dev = 0.01
    
    process_spectral_data(input_directory, output_directory, noise_std=noise_std_dev)