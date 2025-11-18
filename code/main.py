from torchvision import transforms
import torch.utils.data as data
import numpy as np
import random
import torch, torchvision
from torchvision import datasets, transforms
from torch import nn, optim
from torch.nn import functional as F
from PIL import Image, ImageFilter
import os
import scipy.io as sio
class EyeData(data.Dataset):
    def __init__(self, dataPath, labelpath, split = 'train', imSize=(200,200), dataSize=1e10):

        self.dataPath = dataPath
        self.imSize = imSize
        self.img_lists = []
        self.gaze_angles = np.zeros((0,2))
        
        print('Loading UnityEyes dataset...')

        label_data = sio.loadmat(labelpath) 
        img_names = os.listdir(dataPath)

        for k in img_names:
            if k.endswith('.jpg'):
                self.img_lists.append(os.path.join(dataPath, k))

        gaze_angle = np.hstack((label_data['theta'], label_data['phi']))
        self.gaze_angles = np.vstack((self.gaze_angles,gaze_angle))   # add labels

        # determine dataset size
        self.dataSize = min(len(self.img_lists), dataSize)

        self.transform = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize(self.imSize),
            transforms.ToTensor()
            ])
        
        print('Loaded eye dataset split "%s" with %d images...' % (split, self.dataSize))

    def loadImage(self, path):
        try:
            im = Image.open(path) 
        except OSError:
            raise RuntimeError('Could not read image: ' + path)

        return im


    def __getitem__(self, index):
        img_path = self.img_lists[index]


        img = self.loadImage(img_path)
        img = self.transform(img)


        gaze = self.gaze_angles[index].astype(np.float32) 


        ## 4 classes
        if gaze[0]<0:
            if gaze[1]<0:
                label = 2
            else:
                label = 0
        else:
            if gaze[1]<0:
                label = 3
            else:
                label = 1
        
        return img, torch.tensor(label) 
    
        
    def __len__(self):
        return self.dataSize

# network structure of NEOSTI
class Net(nn.Module):
    def __init__(self, output = 4):
        super(Net, self).__init__()

        self.conv0 = nn.Conv2d(1, 4, kernel_size=5,padding=2,bias=False)
        self.conv1 = nn.Conv2d(4, 4, kernel_size=2,padding=1,bias=False)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=2,padding=1,bias=False)
        # output size = 16 / 15 for kernel_size = 3 / 5
        nn.init.uniform_(self.conv0.weight, a=0, b=1)
        nn.init.uniform_(self.conv1.weight, a=0, b=1)
        nn.init.uniform_(self.conv2.weight, a=0, b=1)
        self.avgpool = nn.AvgPool2d(kernel_size=2,stride=2)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.ReLU1 = nn.ReLU(inplace=True)
        self.ReLU2 = nn.ReLU(inplace=True)

        dim = 8

        self.fc_layers = nn.Sequential(
            nn.Linear(8*int(dim**2), 50),
            nn.ReLU(inplace=True),
            nn.Linear(50, output)
        )

    def forward(self, x):
        # layer 1
        x = self.conv0(x)
        x = self.avgpool(x)
        # layer 2
        x = self.conv1(x)
        x = self.ReLU1(x)
        x = self.maxpool1(x)
        # layer 3
        x = self.conv2(x)
        x = self.ReLU2(x)
        x = self.maxpool2(x)
        # fc
        x = x.view(-1, x.size(1) * x.size(2) * x.size(3))
        x = self.fc_layers(x)
        return x

# binarization for optical layer
def binarize(x, th=0.5):
    y = torch.sign(x-th)
    y[y==0] = -1
    y = (y + 1)/2
    return y

# binarization for electrical layers
def binarize2(x, th=0.5):
    y = torch.sign(x-th)
    y[y==0] = -1
    return y

def clipping(x):
    x[x>1] = 1
    x[x<0] = 0
    return x

def train(model, train_loader, optimizer, epoch, loss_fun):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = loss_fun(output,target)
        loss.backward()
        optimizer.step()

        # binarization
        model.conv0.weight.data = torch.nn.Parameter(binarize(model.conv0.weight.data))
        model.conv1.weight.data = torch.nn.Parameter(binarize2(model.conv1.weight.data))
        model.conv2.weight.data = torch.nn.Parameter(binarize2(model.conv2.weight.data))

        if batch_idx % 50 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))

def test(model, test_loader,prev_correct=0,best_model_name='./model.pth'):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            test_loss += F.cross_entropy(output, target).item() # sum up batch loss
            pred = output.max(1, keepdim=True)[1] # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    correct_rate = 100. * correct / len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.1f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        correct_rate))

    if correct_rate > prev_correct:
        torch.save(model.state_dict(), best_model_name)
        print('Save best model.\n')
        return correct_rate
    else:
        return prev_correct

def print_params(model,accuracy):
    print("===== Information of the trained model =====")
    print('Accuracy: {:.1f}%\n'.format(accuracy))
    print('Conv. Kernel values')
    print('- Layer 1:')
    print(model.conv0.weight.data.cpu().numpy())
    print('\n- Layer 2:')
    print(model.conv1.weight.data.cpu().numpy())
    print('\n- Layer 3:')
    print(model.conv2.weight.data.cpu().numpy())

if __name__ == '__main__':
    # set parameters
    batch_size = 32
    num_epochs = 50
    loss_fun = nn.CrossEntropyLoss().cuda()

    # set paths
    data_path = '../data/train'
    label_path = '../data/train_label.mat'
    test_data_path = '../data/test'
    test_label_path = '../data/test_label.mat'

    best_model_name = 'best_model.pth'

    model = Net(output=4)
    optimizer = optim.Adam(model.parameters(), lr=0.0002)

    # load dataset
    dataTrain = EyeData(dataPath = data_path, labelpath=label_path, split='train', imSize = (64,64))
    train_loader = torch.utils.data.DataLoader(
        dataTrain,
        batch_size=batch_size, shuffle=True,
        num_workers=8, pin_memory=True)
    datatest = EyeData(dataPath = test_data_path, labelpath=test_label_path, split='test', imSize = (64,64))
    test_loader = torch.utils.data.DataLoader(
        datatest, batch_size=batch_size, shuffle=False, 
        num_workers=8, pin_memory=True)

    # training
    correct_rate = 0
    for epoch in range(1, num_epochs + 1):
        train(model,  train_loader, optimizer, epoch,loss_fun)
        correct_rate = test(model,  test_loader, correct_rate, best_model_name)
    
    # print trained model information
    model.load_state_dict(torch.load(best_model_name))
    print_params(model, correct_rate)