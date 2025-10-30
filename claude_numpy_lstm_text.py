import numpy as np
import random

class CharLSTM:
    """LSTM for character-level text generation."""
    
    def __init__(self, chars, hidden_size=128):
        """
        Initialize character-level LSTM.
        
        Args:
            chars: List of unique characters in the vocabulary
            hidden_size: Size of hidden state
        """
        self.chars = sorted(list(set(chars)))
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
        self.hidden_size = hidden_size
        
        # Initialize weights
        scale = 0.01
        
        # LSTM weights (combined for all gates)
        self.Wf = np.random.randn(hidden_size, self.vocab_size + hidden_size) * scale
        self.bf = np.zeros((hidden_size, 1))
        
        self.Wi = np.random.randn(hidden_size, self.vocab_size + hidden_size) * scale
        self.bi = np.zeros((hidden_size, 1))
        
        self.Wc = np.random.randn(hidden_size, self.vocab_size + hidden_size) * scale
        self.bc = np.zeros((hidden_size, 1))
        
        self.Wo = np.random.randn(hidden_size, self.vocab_size + hidden_size) * scale
        self.bo = np.zeros((hidden_size, 1))
        
        # Output layer (to vocabulary)
        self.Wy = np.random.randn(self.vocab_size, hidden_size) * scale
        self.by = np.zeros((self.vocab_size, 1))
        
        # Gradients
        self.dWf = np.zeros_like(self.Wf)
        self.dbf = np.zeros_like(self.bf)
        self.dWi = np.zeros_like(self.Wi)
        self.dbi = np.zeros_like(self.bi)
        self.dWc = np.zeros_like(self.Wc)
        self.dbc = np.zeros_like(self.bc)
        self.dWo = np.zeros_like(self.Wo)
        self.dbo = np.zeros_like(self.bo)
        self.dWy = np.zeros_like(self.Wy)
        self.dby = np.zeros_like(self.by)
    
    def char_to_vector(self, char):
        """Convert character to one-hot vector."""
        vec = np.zeros((self.vocab_size, 1))
        vec[self.char_to_idx[char]] = 1
        return vec
    
    def softmax(self, x):
        """Numerically stable softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def sigmoid(self, x):
        """Sigmoid activation."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def tanh(self, x):
        """Tanh activation."""
        return np.tanh(x)
    
    def forward(self, inputs, h_prev, c_prev):
        """
        Forward pass for a sequence.
        
        Args:
            inputs: List of one-hot vectors
            h_prev: Initial hidden state
            c_prev: Initial cell state
            
        Returns:
            outputs: List of output probability distributions
            cache: Values for backward pass
        """
        xs, hs, cs, fs, i_s, c_tildes, os, ys, ps = {}, {}, {}, {}, {}, {}, {}, {}, {}
        hs[-1] = np.copy(h_prev)
        cs[-1] = np.copy(c_prev)
        
        loss = 0
        
        for t, x in enumerate(inputs):
            xs[t] = x
            
            # Concatenate h and x
            concat = np.vstack((hs[t-1], xs[t]))
            
            # LSTM gates
            fs[t] = self.sigmoid(np.dot(self.Wf, concat) + self.bf)
            i_s[t] = self.sigmoid(np.dot(self.Wi, concat) + self.bi)
            c_tildes[t] = self.tanh(np.dot(self.Wc, concat) + self.bc)
            cs[t] = fs[t] * cs[t-1] + i_s[t] * c_tildes[t]
            os[t] = self.sigmoid(np.dot(self.Wo, concat) + self.bo)
            hs[t] = os[t] * self.tanh(cs[t])
            
            # Output
            ys[t] = np.dot(self.Wy, hs[t]) + self.by
            ps[t] = self.softmax(ys[t])
        
        cache = (xs, hs, cs, fs, i_s, c_tildes, os, ys, ps)
        return ps, hs[len(inputs)-1], cs[len(inputs)-1], cache
    
    def backward(self, targets, cache):
        """
        Backward pass (BPTT).
        
        Args:
            targets: List of target one-hot vectors
            cache: Values from forward pass
            
        Returns:
            loss: Cross-entropy loss
        """
        xs, hs, cs, fs, i_s, c_tildes, os, ys, ps = cache
        
        # Reset gradients
        self.dWf.fill(0)
        self.dbf.fill(0)
        self.dWi.fill(0)
        self.dbi.fill(0)
        self.dWc.fill(0)
        self.dbc.fill(0)
        self.dWo.fill(0)
        self.dbo.fill(0)
        self.dWy.fill(0)
        self.dby.fill(0)
        
        dh_next = np.zeros_like(hs[0])
        dc_next = np.zeros_like(cs[0])
        
        loss = 0
        
        # Backward through time
        for t in reversed(range(len(targets))):
            # Loss (cross-entropy)
            loss += -np.log(ps[t][np.argmax(targets[t]), 0] + 1e-8)
            
            # Gradient through output layer
            dy = np.copy(ps[t])
            dy[np.argmax(targets[t])] -= 1  # Softmax + cross-entropy gradient
            
            self.dWy += np.dot(dy, hs[t].T)
            self.dby += dy
            
            dh = np.dot(self.Wy.T, dy) + dh_next
            
            # Gradient through LSTM cell
            do = dh * self.tanh(cs[t])
            do_input = do * os[t] * (1 - os[t])
            
            dc = dh * os[t] * (1 - self.tanh(cs[t])**2) + dc_next
            
            dc_tilde = dc * i_s[t]
            dc_tilde_input = dc_tilde * (1 - c_tildes[t]**2)
            
            di = dc * c_tildes[t]
            di_input = di * i_s[t] * (1 - i_s[t])
            
            df = dc * cs[t-1]
            df_input = df * fs[t] * (1 - fs[t])
            
            # Concatenated input gradient
            concat = np.vstack((hs[t-1], xs[t]))
            
            self.dWf += np.dot(df_input, concat.T)
            self.dbf += df_input
            
            self.dWi += np.dot(di_input, concat.T)
            self.dbi += di_input
            
            self.dWc += np.dot(dc_tilde_input, concat.T)
            self.dbc += dc_tilde_input
            
            self.dWo += np.dot(do_input, concat.T)
            self.dbo += do_input
            
            dconcat = (np.dot(self.Wf.T, df_input) + 
                      np.dot(self.Wi.T, di_input) +
                      np.dot(self.Wc.T, dc_tilde_input) +
                      np.dot(self.Wo.T, do_input))
            
            dh_next = dconcat[:self.hidden_size, :]
            dc_next = dc * fs[t]
        
        # Clip gradients to prevent exploding gradients
        for dparam in [self.dWf, self.dWi, self.dWc, self.dWo, self.dWy,
                       self.dbf, self.dbi, self.dbc, self.dbo, self.dby]:
            np.clip(dparam, -5, 5, out=dparam)
        
        return loss
    
    def update_weights(self, learning_rate):
        """Update weights using gradients."""
        self.Wf -= learning_rate * self.dWf
        self.bf -= learning_rate * self.dbf
        self.Wi -= learning_rate * self.dWi
        self.bi -= learning_rate * self.dbi
        self.Wc -= learning_rate * self.dWc
        self.bc -= learning_rate * self.dbc
        self.Wo -= learning_rate * self.dWo
        self.bo -= learning_rate * self.dbo
        self.Wy -= learning_rate * self.dWy
        self.by -= learning_rate * self.dby
    
    def sample(self, seed_text, length=100, temperature=1.0):
        """
        Generate text by sampling from the model.
        
        Args:
            seed_text: Starting text
            length: Number of characters to generate
            temperature: Sampling temperature (higher = more random)
            
        Returns:
            Generated text
        """
        h = np.zeros((self.hidden_size, 1))
        c = np.zeros((self.hidden_size, 1))
        
        generated = seed_text
        
        # Process seed text
        for char in seed_text:
            x = self.char_to_vector(char)
            concat = np.vstack((h, x))
            
            f = self.sigmoid(np.dot(self.Wf, concat) + self.bf)
            i = self.sigmoid(np.dot(self.Wi, concat) + self.bi)
            c_tilde = self.tanh(np.dot(self.Wc, concat) + self.bc)
            c = f * c + i * c_tilde
            o = self.sigmoid(np.dot(self.Wo, concat) + self.bo)
            h = o * self.tanh(c)
        
        # Generate new characters
        for _ in range(length):
            x = self.char_to_vector(generated[-1])
            concat = np.vstack((h, x))
            
            f = self.sigmoid(np.dot(self.Wf, concat) + self.bf)
            i = self.sigmoid(np.dot(self.Wi, concat) + self.bi)
            c_tilde = self.tanh(np.dot(self.Wc, concat) + self.bc)
            c = f * c + i * c_tilde
            o = self.sigmoid(np.dot(self.Wo, concat) + self.bo)
            h = o * self.tanh(c)
            
            y = np.dot(self.Wy, h) + self.by
            
            # Apply temperature
            p = np.exp(y / temperature) / np.sum(np.exp(y / temperature))
            
            # Sample character
            idx = np.random.choice(range(self.vocab_size), p=p.ravel())
            char = self.idx_to_char[idx]
            generated += char
        
        return generated


# Training example
if __name__ == "__main__":
    # Sample text (you can replace with any text)
    text = """To be or not to be, that is the question.
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause—there's the respect
That makes calamity of so long life."""
    
    print("Training character-level LSTM on Shakespeare...")
    print(f"Text length: {len(text)} characters")
    print(f"Unique characters: {len(set(text))}\n")
    
    # Initialize model
    model = CharLSTM(text, hidden_size=256)
    
    # Training parameters
    seq_length = 25  # Length of sequences to train on
    learning_rate = 0.1
    
    # Train
    n_iterations = 2000
    smooth_loss = -np.log(1.0 / model.vocab_size) * seq_length
    
    for iteration in range(n_iterations):
        # Sample random starting point
        start_idx = random.randint(0, len(text) - seq_length - 1)
        
        # Prepare input and target sequences
        inputs = [model.char_to_vector(ch) for ch in text[start_idx:start_idx + seq_length]]
        targets = [model.char_to_vector(ch) for ch in text[start_idx + 1:start_idx + seq_length + 1]]
        
        # Forward pass
        h_prev = np.zeros((model.hidden_size, 1))
        c_prev = np.zeros((model.hidden_size, 1))
        ps, _, _, cache = model.forward(inputs, h_prev, c_prev)
        
        # Backward pass
        loss = model.backward(targets, cache)
        
        # Update weights
        model.update_weights(learning_rate)
        
        # Track loss
        smooth_loss = smooth_loss * 0.999 + loss * 0.001
        
        # Print progress and sample
        if iteration % 200 == 0:
            print(f"\nIteration {iteration}, Loss: {smooth_loss:.4f}")
            sample = model.sample("To be", length=100, temperature=0.8)
            print(f"Sample: {sample}\n")
    
    print("\n" + "="*60)
    print("Training complete! Generating samples:")
    print("="*60)
    
    # Generate samples with different temperatures
    for temp in [0.5, 1.0, 1.5]:
        print(f"\nTemperature {temp}:")
        sample = model.sample("To ", length=200, temperature=temp)
        print(sample)