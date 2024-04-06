# [The Principles of Deep Learning Theory](https://arxiv.org/pdf/2106.10165.pdf)

<img src="https://github.com/Unanimad/PPGEEC2318--APRENDIZADO-DE-MAQUINA-20241/assets/5610653/0955408e-f569-4454-9254-6673120d8304" width=600/>

## Main Concepts
Deep learning models are trained with real-world data to solve problems. They use deep neural networks, which are like `recipes` for transforming an input through many `layers` of components into an `output`. Each neural network is basically a list of instructions for computing a complex function, made up of computational units called `neurons`. These networks are parameterized by firing `thresholds` and `weighted` connections between neurons. Two crucial aspects are `width`, which refers to the number of neurons in each layer, and `depth`, indicating how many layers the network has.

Neurons are fundamental elements of neural networks, performing a simple function by considering a weighted sum of `input signals` and deciding whether or not to "fire" based on a threshold. The layers, in turn, are sets of neurons grouped at different stages of information processing. Representation learning, a key concept, refers to the ability of neural networks to learn useful representations of data throughout the training process. During this process, network parameters are adjusted to minimize the error between model predictions and actual results. An important principle is that of sparseness, which encourages networks to use only a small number of connections and active neurons, making the model more efficient and interpretable.

## Theoretical Implications

### Theoretical Minimum

É fundamental entender os fundamentos matemáticos por trás dos modelos de aprendizado profundo. Por exemplo, compreender como as palavras podem ser representadas numericamente usando técnicas como vetores de palavras (_word embeddings_) ou _one-hot encoding_.

<details>
  <summary>Python code</summary>

```
from sklearn.feature_extraction.text import CountVectorizer

# Texto de exemplo
corpus = ["Este é um exemplo de texto",
          "Este é outro exemplo de texto"]

# Criar uma matriz de contagem de palavras (one-hot encoding)
vectorizer = CountVectorizer(binary=True)
X = vectorizer.fit_transform(corpus)

print("Vocabulário:", vectorizer.get_feature_names())
print("Representação one-hot do primeiro documento:")
print(X.toarray()[0])
```
</details>

### Perturbation Theory
Pode ser aplicada para entender como pequenas alterações nessas variáveis afetam a precisão do modelo. Por exemplo, ao ajustar a taxa de aprendizado durante o treinamento de uma rede neural, podemos observar como isso influencia a velocidade de convergência e a precisão do modelo.

<details>
  <summary>Python code</summary>

```
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Carregar conjunto de dados
newsgroups = fetch_20newsgroups(subset='all')

# Vetorizar texto
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(newsgroups.data)
y = newsgroups.target

# Dividir conjunto de dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Treinar modelo de regressão logística com diferentes taxas de aprendizado
for lr in [0.01, 0.1, 1.0]:
    model = LogisticRegression(C=1.0, solver='liblinear', max_iter=1000, random_state=42, 
                               penalty='l2', class_weight='balanced', 
                               multi_class='auto', tol=0.0001, verbose=0,
                               warm_start=False, n_jobs=None, l1_ratio=None)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Acurácia com taxa de aprendizado {lr}: {acc}")

```

</details>

### Interacting Theory
Em um modelo de classificação de texto, as interações entre as palavras e suas representações são cruciais. Por exemplo, em uma rede neural recorrente (RNN), as conexões entre palavras em uma frase são dinamicamente atualizadas com base nas interações anteriores, permitindo ao modelo capturar dependências de longo prazo no texto. 

<details>
  <summary>Python code</summary>

```
import numpy as np
from keras.models import Sequential
from keras.layers import LSTM, Dense, Embedding
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences

# Texto de exemplo
texts = ["Este é um exemplo de texto", 
         "Outro exemplo de texto"]

# Tokenização
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)

# Pad sequences
max_sequence_length = max([len(seq) for seq in sequences])
padded_sequences = pad_sequences(sequences, maxlen=max_sequence_length)

# Definir modelo LSTM
model = Sequential()
model.add(Embedding(input_dim=len(tokenizer.word_index) + 1, output_dim=100, input_length=max_sequence_length))
model.add(LSTM(units=64))
model.add(Dense(units=1, activation='sigmoid'))

# Compilar modelo
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Treinar modelo
labels = np.array([0, 1])  # exemplo de rótulos binários
model.fit(padded_sequences, labels, epochs=10, batch_size=1, verbose=1)
```
</details>

### Effective Theory
Para simplificar modelos de classificação de texto e torná-los mais eficazes, técnicas como redução de dimensionalidade podem ser aplicadas. Por exemplo, ao usar um modelo de classificação de texto baseado em redes neurais convolucionais (CNN), podemos aplicar técnicas de _pooling_ para reduzir o tamanho das representações de texto, mantendo apenas as características mais importantes para a tarefa de classificação. Isso resulta em modelos mais eficazes, capazes de processar grandes volumes de texto de forma eficiente e com melhor interpretabilidade.

<details>
  <summary>Python code</summary>
```
from sklearn.decomposition import PCA
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

# Carregar conjunto de dados
newsgroups = fetch_20newsgroups(subset='all')

# Vetorizar texto
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(newsgroups.data)

# Reduzir dimensionalidade com PCA
pca = PCA(n_components=100)
X_reduced = pca.fit_transform(X)

print("Dimensões antes da redução:", X.shape)
print("Dimensões após a redução:", X_reduced.shape)
```
</details>




## Avaliação Crítica
