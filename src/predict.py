import torch
import torchvision
from torchvision import transforms
from PIL import Image
import json
import os

class MultiTaskTreeModel(torch.nn.Module):
    def __init__(self, num_species):
        super(MultiTaskTreeModel, self).__init__()
        self.backbone = torchvision.models.resnet18(weights=None)  # No need for pre-trained weights here
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = torch.nn.Identity()
        self.dbh_head = torch.nn.Linear(num_ftrs, 1)
        self.height_head = torch.nn.Linear(num_ftrs, 1)
        self.species_head = torch.nn.Linear(num_ftrs, num_species)

    def forward(self, x):
        features = self.backbone(x)
        return {
            "dbh": self.dbh_head(features).squeeze(1),
            "height": self.height_head(features).squeeze(1),
            "species": self.species_head(features)
        }


#Step 2: Prediction Function
def predict_real_image(image_path, model_path, species_map_path):
    """
    Loads the trained model and runs a prediction on a single user image.
    """
    if not os.path.exists(image_path):
        print(f"ERROR: Cannot find image at '{image_path}'")
        return

    # Load the species mapping dictionary
    try:
        with open(species_map_path, 'r') as f:
            idx_to_species = json.load(f)
        num_species = len(idx_to_species)
    except FileNotFoundError:
        print(f"ERROR: Cannot find species map at '{species_map_path}'.")
        print("Please run the main training script first to generate this file.")
        return

    # Load the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskTreeModel(num_species=num_species).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    except FileNotFoundError:
        print(f"ERROR: Cannot find model file at '{model_path}'.")
        print("Please run the main training script first to generate this file.")
        return

    # Define the same image transforms used in training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Open, transform, and predict
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    print(f"\n--- Running prediction for: {image_path} ---")
    with torch.no_grad():
        predictions = model(image_tensor)

    predicted_dbh = predictions["dbh"].item()
    predicted_height = predictions["height"].item()
    predicted_species_idx = str(torch.argmax(predictions["species"], dim=1).item())
    predicted_species = idx_to_species.get(predicted_species_idx, "UNKNOWN")

    print(f"Model's Guess")
    print(f"  - Predicted DBH: {predicted_dbh:.1f} cm")
    print(f"  - Predicted Height: {predicted_height:.1f} m")
    print(f"  - Predicted Species: {predicted_species}")

    # Calculate carbon credit based on the guess
    a, b = (0.15, 2.5)
    current_biomass_kg = a * (predicted_dbh ** b) if predicted_dbh > 0 else 0
    current_carbon_kg = current_biomass_kg * 0.5
    co2e_next_year_kg = (current_biomass_kg * 0.04) * 0.5 * 3.67

    print(f"\nEstimated Carbon Stock: {current_carbon_kg:.2f} kg")
    print(f"Estimated Sequestration Next Year: {co2e_next_year_kg:.2f} kg of CO2e")


if __name__ == '__main__':
    IMAGE_TO_TEST = "my_tree.jpg"

    MODEL_FILE = "trained_tree_model.pth"
    SPECIES_MAP_FILE = "species_map.json"

    predict_real_image(
        image_path=IMAGE_TO_TEST,
        model_path=MODEL_FILE,
        species_map_path=SPECIES_MAP_FILE
    )