'''
basic hugging face tokenization for Shakespeare

some anthropic
'''
from transformers import AutoTokenizer
import random

class ShakepeareTokenizer:
    '''
    probably should be child
    '''
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")

    def __call__(self, *args, **kwds):
        self.tokenizer.tokenize(*args, **kwds)

    def tokenize(self, *args, **kwds):
        return self.tokenizer.tokenize(*args, **kwds)

    def encode(self, *args, **kwds):
        return self.tokenizer.encode(*args, **kwds)

    def decode(self, *args, **kwds):
        return self.tokenizer.decode(*args, **kwds)
    
    def tokenize_paragraphs(self, filename):
        """
        Open a file, iterate through paragraphs (separated by empty lines),
        and tokenize each paragraph.
        
        Args:
            filename: Path to the text file
            model_name: HuggingFace model for tokenizer
        
        Yields:
            tuple: (paragraph_num, paragraph_text, tokens, token_ids)
        Claude
        """        
        # Read file and split by empty lines
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read()
        
        # Split by one or more empty lines
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        
        # Tokenize each paragraph
        for idx, para in enumerate(paragraphs, 1):
            tokens = self.tokenizer.tokenize(para)
            token_ids = self.tokenizer.encode(para, add_special_tokens=True)
            
            yield idx, para, tokens, token_ids

def make_train_and_test_shakepeare():
    tokenizer = ShakepeareTokenizer()
    para_gen = tokenizer.tokenize_paragraphs("shakespeare.txt")

    train_tok_li = []
    train_ids_li = []
    test_tok_li = []
    test_ids_li = []

    for para_num, text, tokens, token_ids in para_gen:
           
        dice_roll = random.randint(1, 10)
        if dice_roll > 1:
            train_tok_li.append(tokens)
            train_ids_li.append(token_ids)
        else:
            test_tok_li.append(tokens)
            test_ids_li.append(token_ids)

    return train_tok_li, train_ids_li, test_tok_li, test_ids_li

if __name__ == "__main__":
    # Load a tokenizer
    tokenizer = ShakepeareTokenizer()

    # Tokenize text
    text = "Hello, how are you?"
    tokens = tokenizer.tokenize(text)
    print(tokens)
    # Output: ['hello', ',', 'how', 'are', 'you', '?']

    # Encode to IDs
    encoded = tokenizer.encode(text)
    print(encoded)
    # Output: [101, 7592, 1010, 2129, 2024, 2017, 1029, 102]

    # Decode back to text
    decoded = tokenizer.decode(encoded)
    print(decoded)
    # Output: "[CLS] hello, how are you? [SEP]"

    para_gen = tokenizer.tokenize_paragraphs("shakespeare.txt")
    for para_num, text, tokens, token_ids in para_gen:
        print(f"\n=== Paragraph {para_num} ===")
        print(f"Text: {text[:10]}...")
        print(f"Tokens: {tokens[:10]}...")  # First 10 tokens
        print(f"Token count: {len(token_ids)}")

