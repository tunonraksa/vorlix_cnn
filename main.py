import os
import librosa # for audio processing
import os
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
import random
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_spectogram(audio_path, output_path, fixed_length=3):
    y, sr = librosa.load(audio_path, sr=16000) # y = audio time series, sr = sample rate
    y = librosa.util.fix_length(y, size=int(fixed_length * sr))

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128) # creates a mel-scaled spectrogram with 128 frequency bins
    S_DB = librosa.power_to_db(S, ref=np.max) # convert power to decibel scale for better visibility

    spectrogram = (S_DB - S_DB.min()) / (S_DB.max() - S_DB.min())
    plt.figure(figsize=(2.24,2.24)) # when saved, this will be 224x224 pixel images
    librosa.display.specshow(spectrogram, sr=sr, x_axis=None, y_axis=None) #displays the spectrogram
    plt.axis('off')
    plt.tight_layout(pad=0)

    plt.savefig(output_path, bbox_inches='tight', pad_inches=0) # saves the image to the disk

    plt.close() # close the figure, freeing up memory

def convert_all(source_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True) # if output folder does not exist, make it


    for label in os.listdir(source_dir): # loop over subfolders
        input_subdir = os.path.join(source_dir, label) # path to the current subfolder
        if not os.path.isdir(input_subdir): continue

        output_subdir = os.path.join(output_dir, 'fake' if label != 'real' else 'real') # all fake folders go into the 'fake' output folder
        os.makedirs(output_subdir, exist_ok=True) #makes both the real and fake folder inside spectrograms

        for filename in os.listdir(input_subdir):
            if filename.endswith(".wav"):
                input_file = os.path.join(input_subdir, filename)
                output_file = os.path.join(output_subdir, filename.replace('.wav', '.png'))

                if os.path.exists(output_file):
                    continue
                save_spectogram(input_file, output_file) # converts and saves spectrogram image


#CNN MODEL!!! Pytorch


class VoiceDeepfakeCNN(nn.Module):
    def __init__(self): # create layers
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32) # baychnorm stabilizes training by normalizing, also prevents overfitting
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.4)
        self.fc1 = nn.Linear(128 * 28 * 28, 128) # hidden layer
        self.fc2 = nn.Linear(128, 2) # output layer

    def forward(self, x): #degine how the data flows
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 128 * 28 * 28)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)



def train_model(spectrogram_dir, num_epochs=15):
    transform = transforms.Compose([transforms.Grayscale(), transforms.Resize((224, 224)), transforms.ToTensor()])

    dataset = datasets.ImageFolder(root=spectrogram_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = VoiceDeepfakeCNN() # instantiate the CNN model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # use GPU is available
    model.to(device) # move model to device

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss() # Loss Function

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for inputs, labels in loader: # Loop over batches
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(inputs)
            loss = criterion(out, labels)
            loss.backward() #backpropagation
            optimizer.step() # update weights
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, Loss: {total_loss:.4f}")  # Log training loss


    torch.save(model.state_dict(), "deepfake_cnn.pth")
    print("Model saved to deepfake_cnn.pth")


def generate_spectrogram_for_test(audio_path, output_path="temp.png"):
    save_spectogram(audio_path, output_path)
    return output_path

def predict_audio(model, audio_path, device='cpu'):
    spectrogram_path = generate_spectrogram_for_test(audio_path)
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    image = Image.open(spectrogram_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device) # applies transforms and adds a batch dimension, also moves the tensor to the same device as the model
    model.eval()

    with torch.no_grad():
        output = model(input_tensor) #feeds image into CNN

        probs = torch.softmax(output, dim=1)
        print(f"Probabilities for {audio_path}: {probs.cpu().numpy()}")

        pred = torch.argmax(output, dim=1).item() # gets index of highest logit, and converts the tensor into an int
        os.remove(spectrogram_path) # removes the spectrogram image

        return "Fake" if pred == 0 else "Real"





if __name__ == "__main__":
    source_audio_dir = "simple_dataset"
    output_spectrogram_dir = "simple_spectrograms"

    set_seed(42)


    import shutil
    shutil.rmtree(output_spectrogram_dir, ignore_errors=True)

    # Convert all .wav files into spectrogram
    convert_all(source_audio_dir, output_spectrogram_dir)

    from torchvision import datasets

    dataset = datasets.ImageFolder(output_spectrogram_dir)
    print("Label mapping:", dataset.class_to_idx)

    # Train the CNN model using spectrograms
    train_model(output_spectrogram_dir, num_epochs=30)

    # Load trained model for testing
    model = VoiceDeepfakeCNN()
    model.load_state_dict(torch.load("deepfake_cnn.pth", map_location='cpu'))
    model.to('cpu')

    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    import matplotlib.pyplot as plt
    from torchvision import transforms, datasets
    from torch.utils.data import DataLoader

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = datasets.ImageFolder(root=output_spectrogram_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    y_true = []
    y_pred = []

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print(f"Collected {len(y_true)} labels and {len(y_pred)} predictions.")


    if len(y_true) == 0 or len(y_pred) == 0:
        print("No labels collected.")
    else:
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"])
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.show()

    # Test on tun voice audio file
    test_audio_1 = "LJ002-0017.wav"
    prediction_1 = predict_audio(model, test_audio_1)
    print(f"Prediction for {test_audio_1}: {prediction_1}")

    # Test on deepfake voice audio file
    test_audio_2 = "LJ001-0051_gen.wav"
    prediction_2 = predict_audio(model, test_audio_2)
    print(f"Prediction for {test_audio_2}: {prediction_2}")

    # # Test on tun voice audio file
    # test_audio_1 = "LJ002-0017.wav"
    # prediction_1 = predict_audio(model, test_audio_1)
    # print(f"Prediction for {test_audio_1}: {prediction_1}")
    #
    # # Test on deepfake voice audio file
    # test_audio_2 = "LJ001-0051_gen.wav"
    # prediction_2 = predict_audio(model, test_audio_2)
    # print(f"Prediction for {test_audio_2}: {prediction_2}")