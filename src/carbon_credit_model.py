import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import glob
import json

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# --- Step 2: Real NEON Data Loading & Merging ---
def load_and_merge_neon_data(data_directory):
    """
    Finds and loads both the 'apparent' (measurements) and 'mappingandtagging'
    (species ID) files, then merges them into a single master DataFrame.
    """
    print(f"Searching for NEON data in: {data_directory}")

    # Find all measurement files
    apparent_pattern = os.path.join(data_directory, '**', '*apparent*.csv')
    apparent_files = glob.glob(apparent_pattern, recursive=True)
    if not apparent_files:
        print("ERROR: No 'apparent' (measurement) CSV files were found.")
        return pd.DataFrame()
    print(f"Found {len(apparent_files)} measurement files.")

    # Find all species mapping files
    mapping_pattern = os.path.join(data_directory, '**', '*mappingandtagging*.csv')
    mapping_files = glob.glob(mapping_pattern, recursive=True)
    if not mapping_files:
        print("ERROR: No 'mappingandtagging' (species) CSV files were found.")
        return pd.DataFrame()
    print(f"Found {len(mapping_files)} species mapping files.")

    # Load and concatenate all files of each type
    apparent_df = pd.concat([pd.read_csv(f, low_memory=False) for f in apparent_files], ignore_index=True)
    mapping_df = pd.concat([pd.read_csv(f, low_memory=False) for f in mapping_files], ignore_index=True)

    # Keep only the essential columns from the mapping file to avoid conflicts
    mapping_df = mapping_df[['individualID', 'taxonID']].drop_duplicates()

    print(f"Total measurement records: {len(apparent_df)}")
    print(f"Total unique species mappings: {len(mapping_df)}")

    # Merge the two dataframes on the 'individualID' column
    print("Merging measurement data with species data...")
    master_df = pd.merge(apparent_df, mapping_df, on='individualID', how='left')

    print(f"Total records after merging: {len(master_df)}")
    return master_df

# --- Step 3: Custom PyTorch Dataset ---
class TreeDataset(Dataset):
    def __init__(self, df, species_to_idx, transform=None):
        self.df = df
        self.transform = transform
        self.species_to_idx = species_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row['image_path']).convert("RGB")
        if self.transform:
            image = self.transform(image)
        dbh = torch.tensor(row['dbh'], dtype=torch.float32)
        height = torch.tensor(row['height'], dtype=torch.float32)
        species_label = torch.tensor(self.species_to_idx[row['species_label']], dtype=torch.long)
        return image, {"dbh": dbh, "height": height, "species": species_label}

# --- Step 4: Model Architecture ---
class MultiTaskTreeModel(nn.Module):
    def __init__(self, num_species):
        super(MultiTaskTreeModel, self).__init__()
        self.backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.dbh_head = nn.Linear(num_ftrs, 1)
        self.height_head = nn.Linear(num_ftrs, 1)
        self.species_head = nn.Linear(num_ftrs, num_species)

    def forward(self, x):
        features = self.backbone(x)
        return {
            "dbh": self.dbh_head(features).squeeze(1),
            "height": self.height_head(features).squeeze(1),
            "species": self.species_head(features)
        }

# --- Step 5: Training Function ---
def train_model(model, train_loader, val_loader, num_epochs):
    loss_dbh_fn = nn.MSELoss()
    loss_height_fn = nn.MSELoss()
    loss_species_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            images, dbh_labels, height_labels, species_labels = \
                images.to(device), labels["dbh"].to(device), labels["height"].to(device), labels["species"].to(device)
            optimizer.zero_grad()
            outputs = model(images)
            l_dbh = loss_dbh_fn(outputs["dbh"], dbh_labels)
            l_height = loss_height_fn(outputs["height"], height_labels)
            l_species = loss_species_fn(outputs["species"], species_labels)
            total_loss = l_dbh + l_height + l_species
            total_loss.backward()
            optimizer.step()
            running_loss += total_loss.item()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                images, dbh_labels, height_labels, species_labels = \
                    images.to(device), labels["dbh"].to(device), labels["height"].to(device), labels["species"].to(device)
                outputs = model(images)
                total_loss = loss_dbh_fn(outputs["dbh"], dbh_labels) + \
                             loss_height_fn(outputs["height"], height_labels) + \
                             loss_species_fn(outputs["species"], species_labels)
                val_loss += total_loss.item()
        print(f"Epoch {epoch+1}, Train Loss: {running_loss / len(train_loader):.4f}, Val Loss: {val_loss / len(val_loader):.4f}")
    print("Training finished.")
    torch.save(model.state_dict(), "trained_tree_model.pth")

# --- Step 6: Inference Function ---
def predict_carbon_credit(user_image_path, model, transform, idx_to_species):
    print(f"\n--- Running prediction for {user_image_path} ---")
    model.eval()
    image = Image.open(user_image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        predictions = model(image_tensor)
    predicted_dbh = predictions["dbh"].item()
    predicted_height = predictions["height"].item()
    predicted_species_idx = torch.argmax(predictions["species"], dim=1).item()
    predicted_species = idx_to_species.get(predicted_species_idx, "UNKNOWN")
    print(f"Model Predictions: DBH: {predicted_dbh:.1f} cm, Height: {predicted_height:.1f} m, Species: {predicted_species}")
    a, b = (0.15, 2.5) # Generic allometric coefficients
    current_biomass_kg = a * (predicted_dbh ** b) if predicted_dbh > 0 else 0
    current_carbon_kg = current_biomass_kg * 0.5
    print(f"Estimated Current Carbon Stock: {current_carbon_kg:.2f} kg")
    co2e_next_year_kg = (current_biomass_kg * 0.04) * 0.5 * 3.67 # Growth * Carbon % * C to CO2e
    print(f"Estimated Sequestration Next Year: {co2e_next_year_kg:.2f} kg of CO2e")

# --- Main Execution Block ---
if __name__ == '__main__':
    NEON_DATA_DIR = "NEON_struct-plant"
    master_df = load_and_merge_neon_data(NEON_DATA_DIR)
    if not master_df.empty:
        print("Cleaning data...")
        master_df = master_df.rename(columns={'stemDiameter': 'dbh', 'taxonID': 'species_label'})
        required_columns = ['dbh', 'height', 'species_label']
        master_df.dropna(subset=required_columns, inplace=True)
        print(f"Records after cleaning and merging: {len(master_df)}")
        if not master_df.empty:
            print("Generating placeholder images...")
            IMAGE_DIR = "processed_images"
            os.makedirs(IMAGE_DIR, exist_ok=True)
            master_df['image_path'] = [os.path.join(IMAGE_DIR, f"tree_{i}.png") for i in range(len(master_df))]
            for path in tqdm(master_df['image_path'], desc="Saving placeholder images"):
                if not os.path.exists(path): # Only create if it doesn't exist
                    img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
                    img.save(path)
            SPECIES_LIST = master_df['species_label'].unique().tolist()
            species_to_idx = {s: i for i, s in enumerate(SPECIES_LIST)}
            idx_to_species = {i: s for s, i in species_to_idx.items()}
            print("Saving species map to species_map.json...")
            with open("species_map.json", 'w') as f:
                string_key_map = {str(k): v for k, v in idx_to_species.items()}
                json.dump(string_key_map, f)
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            train_df, val_df = train_test_split(master_df, test_size=0.2, random_state=42)
            train_dataset = TreeDataset(train_df, species_to_idx, transform)
            val_dataset = TreeDataset(val_df, species_to_idx, transform)
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
            model = MultiTaskTreeModel(num_species=len(SPECIES_LIST)).to(device)
            train_model(model, train_loader, val_loader, num_epochs=10)
            inference_model = MultiTaskTreeModel(num_species=len(SPECIES_LIST)).to(device)
            inference_model.load_state_dict(torch.load("trained_tree_model.pth"))
            if not val_df.empty:
                test_image_path = val_df.iloc[0]['image_path']
                predict_carbon_credit(test_image_path, inference_model, transform, idx_to_species)
        else:
            print("No valid data remaining after cleaning. Halting execution.")