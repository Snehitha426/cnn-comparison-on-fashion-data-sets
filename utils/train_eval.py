import torch
import time

def train_model(model, train_loader, criterion, optimizer, device, epochs=1):
    model.train()
    avg_loss = 0.0  # Initialize outside loop

    for epoch in range(epochs):
        running_loss = 0.0
        total_steps = len(train_loader)
        start_time = time.time()
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (i + 1) % 100 == 0 or (i + 1) == total_steps:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{total_steps}], Loss: {loss.item():.4f}")

        avg_loss = running_loss / total_steps
        duration = time.time() - start_time
        print(f"✅ Epoch [{epoch+1}/{epochs}] completed in {duration:.2f}s, Avg Loss: {avg_loss:.4f}")

    return avg_loss  # Correctly returns after all epochs


def evaluate_model(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"✅ Evaluation Accuracy: {accuracy:.2f}%")
    return accuracy
