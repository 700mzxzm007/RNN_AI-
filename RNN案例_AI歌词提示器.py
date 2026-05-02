import time

import torch
import torch.nn as nn
import jieba
from torch.utils.data import DataLoader,Dataset
from torch.optim import Adam


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def create_vocabulary():
    txt_url = "./data/jaychou_lyrics.txt"
    vocal_list = []
    for line in open(txt_url,encoding="utf-8"):
        vocal = jieba.__lcut(line)
        vocal.append(' ')
        if vocal not in vocal_list:
            vocal_list.extend(vocal)
    word_idx,word_sentence_list, vocabulary_size,word_unrepeated = create_vocablulary_idx(vocal_list)
    return vocal_list,word_idx,word_sentence_list, vocabulary_size,word_unrepeated


def create_vocablulary_idx(vocal_list):
    word_unrepeated = []
    word_idx = {}
    word_sentence_list=[]
    for word in vocal_list:
        if word not in word_unrepeated:
            word_unrepeated.append(word)

    word_idx = {word:i for i,word in enumerate(word_unrepeated)}
    for word in vocal_list:
        word_sentence_list.append(word_idx[word])

    return word_idx,word_sentence_list,len(word_unrepeated),word_unrepeated


class LyricsDataset(Dataset):
    def __init__(self,word_idx,word_sentence_list, vocabulary_size,numchart=50):
        self.word_idx = word_idx
        self.word_sentence_list = word_sentence_list
        self.vocabulary_size = vocabulary_size
        self.numchart = numchart

    def __getitem__(self,idx):
        if  idx < 0:
            start = 0
        elif idx >= 0 and idx < len(self.word_sentence_list) - self.numchart - 1:
            start = idx
        else:
            start = len(self.word_sentence_list) - self.numchart -1
        end = start + self.numchart
        x = self.word_sentence_list[start:end]
        y = self.word_sentence_list[start + 1: end + 1]

        x = torch.tensor(x,dtype=torch.long)
        y = torch.tensor(y,dtype=torch.long)
        return x,y

    def __len__(self):
        return len(self.word_sentence_list) - self.numchart

class TextGenerator(nn.Module):
    def __init__(self,vocabulary_size):
        super(TextGenerator,self).__init__()
        self.ebd = nn.Embedding(num_embeddings=vocabulary_size,embedding_dim=128)
        self.rnn = nn.RNN(input_size=128,hidden_size=256,num_layers=1,batch_first=True)
        self.out = nn.Linear(in_features=256,out_features=vocabulary_size)

    def forward(self,inputs,hidden):
        x = self.ebd(inputs)
        x,hidden = self.rnn(x,hidden)
        x = self.out(x)
        return x,hidden

    def init_hidden(self,batch_size):
        return torch.zeros(1,batch_size,256)



def train():
    vocal_list,word_idx,word_sentence_list, vocabulary_size,_ = create_vocabulary()
    dataset = LyricsDataset(word_idx,word_sentence_list, vocabulary_size,numchart=50)

    dataloader = DataLoader(dataset,batch_size=32,shuffle=True)

    model = TextGenerator(vocabulary_size)
    optimizer = Adam(model.parameters(),lr=0.001)
    loss_fc = nn.CrossEntropyLoss()

    epochs = 100
    for epoch in range(epochs):
        for x,y in dataloader:
            # x = x.to(device)
            # y = y.to(device)
            hidden = model.init_hidden(len(y))
            outputs,hidden = model(x,hidden)

            outputs = outputs.reshape(-1,vocabulary_size)
            y = y.reshape(-1)


            loss = loss_fc(outputs,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S',time.localtime())},epoch:{epoch},loss:{loss:.2f}")
    torch.save(model.state_dict(),"./model/TextGenerator3.pth")


def evaluate(vocabulary_size,word_unrepeated,word_idx,generate_len,inputs):
    result_idx = []
    result_idx.append(word_idx[inputs])


    model = TextGenerator(vocabulary_size)
    model.load_state_dict(torch.load("./model/TextGenerator3.pth"))

    model.eval()

    inputs = jieba.__lcut(inputs)
    inputs = [word_idx[word] for word in inputs]
    inputs_tensor = torch.tensor(inputs)
    inputs_tensor = inputs_tensor.reshape(1,-1)

    hidden = model.init_hidden(1)

    for _ in range(generate_len):
        #inputs_tensor = inputs_tensor.to(device)


        outputs,hidden = model(inputs_tensor,hidden)
        #hidden = hidden.to(device)



        idx = torch.argmax(outputs).item()
        result_idx.append(idx)

        inputs_tensor = torch.tensor(idx).reshape(1,-1)


    for idx in result_idx:
        print(word_unrepeated[idx],end="")















if __name__ == '__main__':
    train()

    vocal_list,word_idx,word_sentence_list, vocabulary_size,word_unrepeated = create_vocabulary()
    evaluate(vocabulary_size,word_unrepeated,word_idx,240,"分手")





