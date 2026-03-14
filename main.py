import numpy as np

def sigmoid(x):
    
    return 1 / (1 + np.exp(-x))

def cross_entropy(preds, targets):
    eps = 1e-15
    return - (1/len(targets)) * np.sum(targets * np.log(preds + eps) + (np.ones(len(targets)) - targets) * np.log(np.ones(len(preds)) - preds + eps))

# Skip gram model with negative sampling
class Word2Vec:
    def __init__(self, data, hidden_size):
        vocabulary = set(word for sentence in data for word in sentence.split())
        
        self.weights_i_h = np.random.uniform(-0.1, 0.1, (len(vocabulary), hidden_size))
        self.weights_h_o = np.random.uniform(-0.1, 0.1, ( hidden_size, len(vocabulary)))
        self.vocabulary = dict()
        for i, word in enumerate(vocabulary):
            self.vocabulary[word] = i
        self.words = list(vocabulary)
        
        # neg sampling distribution (unigram distribution raised to the power of 3/4)
        freqs = np.array([sum(sentence.split().count(word) for sentence in data) for word in self.words])
        self.neg_sampling_dist = freqs ** 0.75 / np.sum(freqs ** 0.75)
    
    def choose_neg_samples(self, target, k):
        neg_samples = []
        while len(neg_samples) < k:
            neg_sample = np.random.choice(self.words, p=self.neg_sampling_dist)
            if neg_sample != target:
                neg_samples.append(neg_sample)
        return neg_samples
    
            
    def forward(self, center_word, context_word):
        # weights_i_h is center word embedding
        # weights_h_o is context word embedding
        center_embedding = self.weights_i_h[self.vocabulary[center_word]]
        context_embedding = self.weights_h_o[:, self.vocabulary[context_word]]
        return sigmoid(center_embedding @ context_embedding)
    
    def train(self, sentences, epochs = 10, lr = 0.025, context_window = 2):
        training_data = []
        for sentence in sentences:
            words = sentence.split()
            for i, word in enumerate(words):
                for j in range(max(0, i - context_window), min(len(words), i + context_window + 1)):
                    if j != i:
                        training_data.append((word, words[j]))
        
        for epoch in range(epochs):
            epoch_loss = 0
            for center_word, context_word in training_data:
                negative_samples = self.choose_neg_samples(context_word, 5)
                neg_idx = [self.vocabulary[neg] for neg in negative_samples]
                
                v_center = self.weights_i_h[self.vocabulary[center_word]]
                v_context = self.weights_h_o[:, self.vocabulary[context_word]]
                v_negatives = self.weights_h_o[:, neg_idx]
                
                positive_score = np.array([self.forward(center_word, context_word)]) # or sigmoid(v_center @ v_context)
                negative_scores = np.array([self.forward(center_word, neg_target) for neg_target in negative_samples]) # or sigmoid(v_negatives @ v_center)
                
                loss = cross_entropy(np.concatenate([positive_score, negative_scores]), np.array([1] + [0]*len(negative_samples)))
                
                # We will use cross-entropy instead of MSE as loss function for better convergence in classification tasks
                # In MSE we would have loss = (pred - 1)^2, which can lead to vanishing gradients when pred is close to 1.
                
                # Backpropagation (weight -= learning_rate * devivative of loss w.r.t weights)
                # Chain rule: devivative of loss w.r.t weights = (devivative of loss w.r.t output) * (detivative of output w.r.t weights)
                
                # For output layer (devivative of loss w.r.t output) is (pred - 1) for the target word and pred for the non-target words. (As we use cross entropy and sigmoid activation function)

                # For hidden layer (devivative of loss w.r.t hidden layer) is (devivative of loss w.r.t output) * (derivative of output w.r.t hidden layer) = (pred - gt) @ weights_h_o

                delta_o_pos = positive_score - 1
                delta_o_neg = negative_scores # because gt in this case is 0 for negative samples
                
                delta_h = delta_o_pos * v_context # we want to update only weights corresponding to the context word and v_context = weights_h_o[:, self.vocabulary[context_word]]
                delta_h += v_negatives @ delta_o_neg # analog
                
                self.weights_h_o[:,self.vocabulary[context_word]] -= lr * delta_o_pos * v_center
                self.weights_h_o[:, neg_idx] -= lr * np.outer(v_center, delta_o_neg)
            
                self.weights_i_h[self.vocabulary[center_word]] -= lr * delta_h
                
                epoch_loss += loss
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss}")
        
def load_data(file_path):
    with open(file_path, "r") as f:
        text = f.read().lower()
    sentences = text.split(".")
    return sentences

def similarity(model, word1, word2):
    if word1 not in model.vocabulary or word2 not in model.vocabulary:
        return None
    vec1 = model.weights_i_h[model.vocabulary[word1]]
    vec2 = model.weights_i_h[model.vocabulary[word2]]
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

if __name__ == "__main__":
    sentences = load_data("little_prince.txt")
    model = Word2Vec(sentences, hidden_size=200)
    model.train(sentences)
    
    print("similarity between 'draw' and 'me':", similarity(model, "draw", "me"))
    
    