import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

# Import your custom components
from dataset import SkeletonDataset
from graph import SkeletonGraph
from model import ActionClassifier_STGCN

def train_model():
    # 1. Hardware Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training hardware detected: {device}")

    # 2. Load and Split the Dataset
    print("📁 Loading Video Data...")
    full_dataset = SkeletonDataset(data_dir="./model_ready_data")
    
    # Split: 80% Training, 20% Validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # We shuffle training data to keep it unpredictable, but validation doesn't need shuffling
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    print(f"📊 Dataset split: {train_size} training videos, {val_size} validation videos.")

    # 3. Initialize the Brain and the Skeleton
    print("🧠 Initializing ST-GCN Architecture...")
    model = ActionClassifier_STGCN(num_classes=5).to(device)
    graph = SkeletonGraph()
    A = graph.A.to(device) 

    # 4. Learning Tools
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. The Training & Validation Loop
    num_epochs = 20 # Increased slightly since we are saving the best model anyway
    best_val_acc = 0.0 # Track the highest score
    
    print("\n🔥 Commencing Training with Validation...\n")

    for epoch in range(num_epochs):
        # ==========================================
        # PHASE 1: TRAINING
        # ==========================================
        model.train() 
        running_train_loss = 0.0
        
        for data, labels in train_loader:
            data, labels = data.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(data, A)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            
        train_loss = running_train_loss / len(train_loader)

        # ==========================================
        # PHASE 2: VALIDATION (Testing without learning)
        # ==========================================
        model.eval() # Lock the model (no weights update here)
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad(): # Disable memory tracking to save CPU/GPU power
            for data, labels in val_loader:
                data, labels = data.to(device), labels.to(device)
                
                outputs = model(data, A)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        val_loss = running_val_loss / len(val_loader)
        val_acc = (correct_val / total_val) * 100

        print(f"Epoch [{epoch+1:02d}/{num_epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # ==========================================
        # PHASE 3: SAVE THE BEST WEIGHTS
        # ==========================================
        if val_acc > best_val_acc:
            print(f"   🌟 New best accuracy achieved ({val_acc:.2f}%). Saving weights!")
            best_val_acc = val_acc
            # Save it with a new name so it doesn't overwrite your old one just in case
            torch.save(model.state_dict(), "stgcn_best_weights.pth")

    print(f"\n🎉 Training Complete! Your most accurate AI ({best_val_acc:.2f}%) is saved as 'stgcn_best_weights.pth'")

if __name__ == "__main__":
    train_model()