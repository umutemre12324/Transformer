#%% Libraries

import torch 
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import string
from collections import Counter

#%% Datasets

positive_sentences = [
    "This is amazing!",
    "I love this!",
    "Absolutely fantastic!",
    "Highly recommended!",
    "Best product ever!",
    "Superb quality!",
    "Exceeded my expectations!",
    "A wonderful experience!",
    "Totally worth it!",
    "Five stars!",
    "Incredible product!",
    "I am very happy with this!",
    "Outstanding!",
    "Brilliant quality!",
    "So much fun!",
    "Excellent craftsmanship!",
    "Really impressive!",
    "Made my day!",
    "Could not be better!",
    "Top-notch quality!",
    "Fantastic design!",
    "Love the details!",
    "Highly satisfying!",
    "Absolutely worth buying!",
    "Could not ask for more!",
    "Very well made!",
    "A game-changer!",
    "Best purchase ever!",
    "Simply the best!",
    "Perfect in every way!",
    "Extremely useful!",
    "A must-have!",
    "Worth every penny!",
    "The quality is outstanding!",
    "Unmatched excellence!",
    "So convenient!",
    "Pleasantly surprised!",
    "Great attention to detail!",
    "High quality and durable!",
    "Delightful experience!",
    "I appreciate this so much!",
    "Super comfortable!",
    "Amazing customer service!",
    "Could not be happier!",
    "Such a great find!",
    "Really well designed!",
    "Love the functionality!",
    "Great job!",
    "Super stylish!",
    "Better than expected!",
    "Everything I wanted!",

    "I am extremely satisfied with this product.",
    "This product works perfectly.",
    "The quality is excellent.",
    "I would definitely buy this again.",
    "This was an excellent purchase.",
    "The product feels premium.",
    "I am impressed with the quality.",
    "Everything works as expected.",
    "This product is reliable and useful.",
    "I highly recommend this product.",
    "The design is beautiful.",
    "The performance is excellent.",
    "This is exactly what I needed.",
    "I am very pleased with my purchase.",
    "The product exceeded my expectations.",
    "This is a fantastic choice.",
    "The experience was excellent.",
    "I really enjoyed using this.",
    "The product is easy to use.",
    "The quality feels exceptional.",
    "This product is worth the price.",
    "I am impressed by the performance.",
    "The design is simple and elegant.",
    "This works better than expected.",
    "I would happily recommend it.",
    "The product is incredibly useful.",
    "I had a great experience.",
    "Everything about this product is great.",
    "This is one of my best purchases.",
    "The product feels very durable.",
    "I am completely satisfied.",
    "The customer service was excellent.",
    "The product arrived in perfect condition.",
    "I love how easy this is to use.",
    "The performance is outstanding.",
    "This product is fantastic.",
    "I am very impressed.",
    "This was money well spent.",
    "The product is beautifully designed.",
    "It performs exceptionally well.",
    "I could not be more satisfied.",
    "This product is incredibly convenient.",
    "The quality is better than expected.",
    "I would recommend this to everyone.",
    "This is an excellent product.",
    "The experience was wonderful.",
    "I am happy with every aspect of it.",
    "The product is very comfortable.",
    "It works flawlessly.",
    "This is absolutely worth the investment.",

    "I am really happy with the results.",
    "The product is better than I expected.",
    "This purchase was a great decision.",
    "The materials are excellent.",
    "The product is sturdy and reliable.",
    "I love the overall design.",
    "The interface is very intuitive.",
    "It is incredibly easy to use.",
    "The results are impressive.",
    "This product saved me a lot of time.",
    "I am impressed with the attention to detail.",
    "The product feels professional.",
    "This is a very high-quality product.",
    "I had no problems using it.",
    "Everything was handled perfectly.",
    "The service was fast and professional.",
    "The product is exactly as described.",
    "I am very satisfied with the service.",
    "This is a great value for money.",
    "I absolutely love the performance.",
    "The product is reliable every day.",
    "This exceeded everything I expected.",
    "I would purchase this again.",
    "This is definitely a five-star product.",
    "I am thrilled with this purchase.",
    "The quality is consistently excellent.",
    "This product makes my life easier.",
    "The functionality is fantastic.",
    "The product is comfortable to use.",
    "This is one of the best products I have tried.",
    "The experience was smooth and enjoyable.",
    "I am genuinely impressed.",
    "The product looks fantastic.",
    "The build quality is excellent.",
    "This is a very smart design.",
    "I could not have chosen better.",
    "The product performs incredibly well.",
    "I am extremely happy with my decision.",
    "This product is highly effective.",
    "The quality is absolutely outstanding.",
    "The product is convenient and practical.",
    "This was a wonderful purchase.",
    "I really like the functionality.",
    "The product is pleasant to use.",
    "This is exactly what I was looking for.",
    "I am satisfied with the results.",
    "The product delivers excellent performance.",
    "This is a fantastic experience.",
    "I would strongly recommend it.",
    "Everything about it feels excellent.",

    "The product is surprisingly good.",
    "I am very impressed by the results.",
    "This is a great product for the price.",
    "The quality is remarkable.",
    "I really appreciate the design.",
    "The product works consistently.",
    "This was a very satisfying experience.",
    "I love the overall functionality.",
    "The product is incredibly well made.",
    "I am happy that I bought this.",
    "This is better than similar products.",
    "The product is dependable.",
    "I have had an excellent experience.",
    "This product is highly recommended.",
    "The quality is impressive for the price.",
    "I am pleased with how it performs.",
    "This is a reliable product.",
    "The product is worth every cent.",
    "I love using this product.",
    "This product has been fantastic.",
    "The results are exactly what I wanted.",
    "This is a very pleasant experience.",
    "I am satisfied with the overall quality.",
    "The product is both useful and stylish.",
    "I would definitely recommend it.",
    "This product has excellent features.",
    "The experience has been wonderful.",
    "I am very happy with the purchase.",
    "This product is better than advertised.",
    "The performance is very impressive.",
    "I am glad I chose this product.",
    "This is an outstanding purchase.",
    "The product is easy and enjoyable to use.",
    "The quality is first-class.",
    "I have no complaints at all.",
    "This product is excellent in every way.",
    "I am completely happy with it.",
    "The product offers great performance.",
    "This is a fantastic investment.",
    "The design is both attractive and practical.",
    "I am very satisfied with everything.",
    "This product deserves five stars.",
    "I would gladly buy it again.",
    "This is one of the best purchases I have made.",
    "The product is extremely well designed.",
    "I love the quality and performance.",
    "This has been a great experience.",
    "The product is absolutely fantastic.",
    "I could not be happier with the results."
]


negative_sentences = [
    "I do not like this.",
    "This is terrible.",
    "Absolutely disappointing!",
    "I would not recommend this.",
    "The worst product ever!",
    "Very poor quality!",
    "It failed my expectations!",
    "A terrible experience!",
    "Totally not worth it!",
    "One star!",
    "Awful product!",
    "I am very unhappy with this.",
    "Extremely disappointing!",
    "Poor quality!",
    "Not worth the money!",
    "Terrible craftsmanship!",
    "Really frustrating!",
    "It ruined my day!",
    "Could not be worse!",
    "Very low quality!",
    "Terrible design!",
    "I hate the details!",
    "Very unsatisfying!",
    "Absolutely not worth buying!",
    "I expected much more!",
    "Poorly made!",
    "A complete failure!",
    "Worst purchase ever!",
    "Definitely not the best!",
    "Far from perfect!",
    "Almost completely useless!",
    "Not worth having!",
    "A waste of money!",
    "The quality is terrible!",
    "Very disappointing!",
    "So inconvenient!",
    "Extremely frustrating!",
    "Poor attention to detail!",
    "Low quality and fragile!",
    "A horrible experience!",
    "I regret buying this!",
    "Very uncomfortable!",
    "Terrible customer service!",
    "I could not be more disappointed!",
    "Such a bad purchase!",
    "Poorly designed!",
    "I hate the functionality!",
    "Terrible job!",
    "Very outdated!",
    "Much worse than expected!",
    "Nothing like what I wanted!",

    "I am extremely disappointed with this product.",
    "This product does not work properly.",
    "The quality is terrible.",
    "I would never buy this again.",
    "This was a horrible purchase.",
    "The product feels cheap.",
    "I am disappointed with the quality.",
    "Nothing works as expected.",
    "This product is unreliable.",
    "I would not recommend this product.",
    "The design is awful.",
    "The performance is terrible.",
    "This is not what I needed.",
    "I am very unhappy with my purchase.",
    "The product failed to meet my expectations.",
    "This is a terrible choice.",
    "The experience was awful.",
    "I hated using this.",
    "The product is difficult to use.",
    "The quality feels extremely poor.",
    "This product is not worth the price.",
    "The performance is disappointing.",
    "The design is poorly made.",
    "This works much worse than expected.",
    "I would never recommend it.",
    "The product is almost useless.",
    "I had a terrible experience.",
    "Everything about this product is disappointing.",
    "This is one of my worst purchases.",
    "The product feels very fragile.",
    "I am completely dissatisfied.",
    "The customer service was terrible.",
    "The product arrived damaged.",
    "I hate how difficult this is to use.",
    "The performance is awful.",
    "This product is extremely disappointing.",
    "I am very frustrated.",
    "This was a waste of money.",
    "The product is poorly designed.",
    "It performs terribly.",
    "I could not be more unhappy.",
    "This product is extremely inconvenient.",
    "The quality is worse than expected.",
    "I would not recommend this to anyone.",
    "This is a terrible product.",
    "The experience was horrible.",
    "I regret every aspect of this purchase.",
    "The product is very uncomfortable.",
    "It barely works.",
    "This is absolutely not worth the investment.",

    "I am really unhappy with the results.",
    "The product is worse than I expected.",
    "This purchase was a terrible decision.",
    "The materials are extremely poor.",
    "The product is weak and unreliable.",
    "I dislike the overall design.",
    "The interface is confusing.",
    "It is very difficult to use.",
    "The results are disappointing.",
    "This product wasted a lot of my time.",
    "The attention to detail is terrible.",
    "The product feels unprofessional.",
    "This is a very low-quality product.",
    "I had many problems using it.",
    "Everything was handled poorly.",
    "The service was slow and unprofessional.",
    "The product is not as described.",
    "I am very dissatisfied with the service.",
    "This is terrible value for money.",
    "I hate the performance.",
    "The product is unreliable.",
    "This failed to meet my expectations.",
    "I would never purchase this again.",
    "This definitely deserves one star.",
    "I am extremely unhappy with this purchase.",
    "The quality is consistently poor.",
    "This product makes things harder.",
    "The functionality is terrible.",
    "The product is uncomfortable to use.",
    "This is one of the worst products I have tried.",
    "The experience was frustrating.",
    "I am genuinely disappointed.",
    "The product looks terrible.",
    "The build quality is awful.",
    "This is a poorly designed product.",
    "I definitely chose the wrong product.",
    "The product performs very poorly.",
    "I regret making this decision.",
    "This product is ineffective.",
    "The quality is absolutely terrible.",
    "The product is inconvenient and impractical.",
    "This was a horrible purchase.",
    "I dislike the functionality.",
    "The product is unpleasant to use.",
    "This is nothing like what I expected.",
    "I am dissatisfied with the results.",
    "The product delivers poor performance.",
    "This is a frustrating experience.",
    "I would strongly advise against it.",
    "Everything about it feels terrible.",

    "The product is surprisingly bad.",
    "I am very disappointed by the results.",
    "This is a terrible product for the price.",
    "The quality is extremely poor.",
    "I dislike the design.",
    "The product does not work consistently.",
    "This was a very frustrating experience.",
    "I hate the overall functionality.",
    "The product is badly made.",
    "I regret buying this.",
    "This is worse than similar products.",
    "The product is completely unreliable.",
    "I have had a terrible experience.",
    "This product should not be recommended.",
    "The quality is disappointing for the price.",
    "I am unhappy with how it performs.",
    "This is an unreliable product.",
    "The product is not worth the money.",
    "I dislike using this product.",
    "This product has been awful.",
    "The results are nothing like what I wanted.",
    "This is a very unpleasant experience.",
    "I am dissatisfied with the overall quality.",
    "The product is useless and ugly.",
    "I would definitely not recommend it.",
    "This product has terrible features.",
    "The experience has been horrible.",
    "I am very unhappy with the purchase.",
    "This product is worse than advertised.",
    "The performance is extremely disappointing.",
    "I regret choosing this product.",
    "This is a terrible purchase.",
    "The product is difficult and frustrating to use.",
    "The quality is extremely poor.",
    "I have many complaints about this product.",
    "This product is disappointing in every way.",
    "I am completely unhappy with it.",
    "The product offers terrible performance.",
    "This is a horrible investment.",
    "The design is unattractive and impractical.",
    "I am very dissatisfied with everything.",
    "This product deserves one star.",
    "I would never buy it again.",
    "This is one of the worst purchases I have made.",
    "The product is extremely poorly designed.",
    "I hate the quality and performance.",
    "This has been a terrible experience.",
    "The product is absolutely awful.",
    "I could not be more disappointed with the results."
]

data=positive_sentences+negative_sentences
labels=[1]*len(positive_sentences)+[0]*len(negative_sentences)

#%% preprocessing

def preprocess(text):
    text.lower()
    text=text.translate(str.maketrans("","",string.punctuation))
    return text

data = [preprocess(sentence) for sentence in data]

all_words=" ".join(data).split()
word_counter=Counter(all_words)

vocab={word: idx+1 for idx ,(word,_) in enumerate(word_counter.items())}
vocab["<PAD>"] = 0

max_len=15

def sentence_to_tensor(sentence,vocab, max_len=15):
    
    tokens=sentence.split() # Kelimelere böl
    indices=[vocab.get(word,0) for word in tokens] # İndislere böl
    indices=indices[:max_len]
    indices +=[0]*(max_len-len(indices))
    return torch.tensor(indices)    
    
x=torch.stack([sentence_to_tensor(sentence=sentence, vocab=vocab,max_len=max_len) for sentence in data])
y=torch.tensor(labels)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2, random_state=42)

#%% Model

class TransformerClass(nn.Module):

    def __init__(self,vocab_size, embedding_dim,num_heads,num_layers,hidden_dim,num_classes):
        super(TransformerClass,self).__init__()
        
        self.embedding=nn.Embedding(vocab_size, embedding_dim)
        
        self.pozitional_encoding=nn.Parameter(
            torch.randn(1, max_len, embedding_dim)
        )
        
        encoder_layer=nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True
        )
        
        self.transformer=nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        self.fc=nn.Linear(
            embedding_dim*max_len,
            hidden_dim
        )
        
        self.out=nn.Linear(
            hidden_dim,
            num_classes
        )
        
        
    def forward(self,x):
        
        embedded=self.embedding(x)
        
        embedded=embedded+self.pozitional_encoding
        
        output=self.transformer(embedded)
        
        output=output.reshape(output.size(0),-1)
        
        output=self.fc(output)
        
        output=torch.relu(output)
        
        output=self.out(output)
        
        return output
    
#%% Training

vocab_size=len(vocab)
embedding_dim=32
num_heads=4
num_layers=4
hidden_dim=64
num_classes=1

model=TransformerClass(
    vocab_size,
    embedding_dim,
    num_heads,
    num_layers,
    hidden_dim,
    num_classes
)

criterion=nn.BCELoss()

optimizer=optim.Adam(
    model.parameters(),
    lr=0.0005
)

model.train()

num_epoch=150

for epoch in range(num_epoch):

    optimizer.zero_grad()

    output=model(x_train.long()).squeeze()

    output=torch.sigmoid(output)

    loss=criterion(
        output,
        y_train.float()
    )

    loss.backward()

    optimizer.step()

    print(f"Epoch:{epoch+1}, loss: {loss.item():.4f}")
    
    
#%% Test

model.eval()

with torch.no_grad():

    y_pred=model(x_test.long()).squeeze()

    y_prediction=(y_pred>0.5).float()

accuracy=accuracy_score(
    y_test,
    y_prediction
)

print(f"Test accuracy:{accuracy}")


model.eval()

with torch.no_grad():

    y_train_pred = model(x_train.long()).squeeze()

    y_train_prediction = (y_train_pred > 0.5).float()

train_accuracy = accuracy_score(
    y_train,
    y_train_prediction
)

print(f"Train accuracy: {train_accuracy}")