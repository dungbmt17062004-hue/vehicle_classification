import torch
import torchvision.transforms as transforms
from PIL import Image
import model  # Import mô hình từ file model.py

# Định nghĩa các biến
model_path = 'best_model7.pth'
num_classes = 6  # Số lượng class (bike, car, motorcycle, plane, ship, train)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform cho ảnh đầu vào
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load mô hình
net = model.VehicleCNN(num_classes).to(device)
net.load_state_dict(torch.load(model_path, map_location=device))
net.eval()  # Chuyển mô hình sang chế độ evaluation

# Load và tiền xử lý ảnh
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)  # Thêm batch dimension và chuyển sang device

    # Dự đoán
    with torch.no_grad():
        output = net(image_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        predicted_class = torch.argmax(probabilities).item()

    return predicted_class, probabilities

# Sử dụng hàm predict_image
image_path = 'train.jpg'  # Thay đổi đường dẫn ảnh của bạn
predicted_class, probabilities = predict_image(image_path)

class_names = ['bike', 'car', 'motorcycle', 'plane', 'ship', 'train']  # Tên class
print(f"Predicted class: {class_names[predicted_class]}")
print(f"Probabilities: {probabilities}")