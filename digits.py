import torch
import torch.nn as neuralNetwork
import torch.optim as optimizer
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import pygame
import numpy as numpy
import cv2
import ssl
import os
ssl._create_default_https_context = ssl._create_unverified_context

class artificialNeuralNetwork(neuralNetwork.Module):
    def __init__(self):
        super(artificialNeuralNetwork, self).__init__()
        self.fullyConnectedLayer1 = neuralNetwork.Linear(28*28, 128)
        self.fullyConnectedLayer2 = neuralNetwork.Linear(128, 128)
        self.fullyConnectedLayer3 = neuralNetwork.Linear(128, 128)
        self.fullyConnectedLayer4 = neuralNetwork.Linear(128, 10)
        self.rectifiedLinearUnit = neuralNetwork.ReLU()

    def forward(self, x):
        x = x.view(-1, 28*28) # flattens the image into 1D vector
        x = self.rectifiedLinearUnit(self.fullyConnectedLayer1(x))
        x = self.rectifiedLinearUnit(self.fullyConnectedLayer2(x))
        x = self.rectifiedLinearUnit(self.fullyConnectedLayer3(x))
        x = self.fullyConnectedLayer4(x)
        return x

# loading MNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainingDataSet = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testingDataSet = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

trainingLoader = DataLoader(trainingDataSet, batch_size=64, shuffle=True)
testingLoader = DataLoader(testingDataSet, batch_size=64, shuffle=False)

model = artificialNeuralNetwork()
model_path = 'digit_model.pth'

# check if model exists, if not train it
if os.path.exists(model_path):
    print('Loading existing model...')
    model.load_state_dict(torch.load(model_path))
    model.eval()
else:
    print('Training new model...')
    lossFunction = neuralNetwork.CrossEntropyLoss()
    optimizerAdam = optimizer.Adam(model.parameters(), lr=0.001)

    # training model
    epochs = 20

    for epoch in range(epochs):
        runningLoss = 0.0
        for images, labels in trainingLoader:
            optimizerAdam.zero_grad()
            outputs = model(images)
            loss = lossFunction(outputs, labels)
            loss.backward() # backpropogation
            optimizerAdam.step()
            runningLoss += loss.item()
        print(f'Epoch {epoch+1}, Loss: {runningLoss/len(trainingLoader):.4f}')

    # testing model
    correct = 0
    total = 0
    model.eval() # put the model in evaluation mode

    with torch.no_grad():
        for images, labels in testingLoader:
            outputs = model(images)
            _, prediction = torch.max(outputs, 1) # values, indexes
            # outputs = torch.tensor([[2.1, 0.3, 5.6, 1.2, 0.9, 3.4, 0.8, 0.5, 4.2, 1.0]]), prediction = 2
            total += labels.size(0)
            correct += (prediction == labels).sum().item()
    print(f'Accuracy {100*correct/total:.4f}%')

    # save the model
    torch.save(model.state_dict(), model_path)
    print(f'Model saved to {model_path}')

# game
def drawDigit():
    pygame.init()
    window_size = 280
    display_height = window_size + 50
    screen = pygame.display.set_mode((window_size, display_height))
    pygame.display.set_caption("Draw a number")
    clock = pygame.time.Clock()
    screen.fill((0, 0, 0))
    drawing = False
    prediction = None

    font = pygame.font.Font(None, 36)

    while True:
        # screen.fill(0, 0, 0)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.MOUSEBUTTONDOWN:
                drawing = True
            if event.type == pygame.MOUSEBUTTONUP:
                drawing = False
                prediction = predictDigit(screen)
            if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                screen.fill((0, 0, 0))
                prediction = None

            if event.type == pygame.MOUSEMOTION and drawing:
                pygame.draw.circle(screen, (255, 255, 255), event.pos, 8)

        # display
        if prediction != None:
            text = font.render(f"Prediction: {prediction}", True, (0, 255, 0))
            screen.blit(text, (10, window_size-10))
            text = font.render("Press 'c' to clear", True, (0, 255, 0))
            screen.blit(text, (10, window_size+10))
        
        pygame.display.flip()
        clock.tick(60)

# process drawing from game
def processDrawing(screen):
    surface = pygame.surfarray.array3d(screen)
    gray = numpy.dot(surface[..., :3], [0.2989, 0.587, 0.114]) # convertion to grayscale
    gray = numpy.transpose(gray, (1, 0)) # match MNIST orientation
    gray = cv2.resize(gray, (28,28), interpolation=cv2.INTER_AREA)
    gray = gray.astype(numpy.float32)/255.0
    gray = (gray-0.5)/0.5 # normalize to [-1, 1]
    tensor = torch.tensor(gray, dtype=torch.float32).unsqueeze(0).unsqueeze(0) # [1, 1, 28, 28]
    return tensor

# predict the number
def predictDigit(screen):
    image = processDrawing(screen)
    if image == None:
        return None
    
    model.eval()
    with torch.no_grad():
        output = model(image)
        _, prediction = torch.max(output, 1)
    return prediction.item()

drawDigit()