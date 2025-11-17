import os
from flask import Flask, request, render_template
from PIL import Image
import torch
import torchvision.transforms as transforms
import model  # Import mô hình từ file model.py
import io

app = Flask(__name__)

# Định nghĩa các biến
model_path = 'best_model7.pth'
num_classes = 6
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
net.eval()

# Hàm dự đoán ảnh
def predict_image(image):
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = net(image_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        predicted_class = torch.argmax(probabilities).item()
    return predicted_class, probabilities

class_names = ['bike', 'car', 'motorcycle', 'plane', 'ship', 'train']

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', message='No file part')
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', message='No selected file')
        if file:
            try:
                img = Image.open(file).convert('RGB')
                predicted_class, probabilities = predict_image(img)
                prediction = class_names[predicted_class]

                # Convert image to base64 for display
                img_bytes = io.BytesIO()
                img.save(img_bytes, format='PNG')
                img_bytes = img_bytes.getvalue()
                import base64
                img_base64 = base64.b64encode(img_bytes).decode('utf-8')
                img_src = f'data:image/png;base64,{img_base64}'

                return render_template('index.html', prediction=prediction, image_src=img_src)
            except Exception as e:
                return render_template('index.html', message=f'Error: {e}')
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)