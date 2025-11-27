import torch
from torch_geometric.loader import DataLoader as GraphDataLoader
from transformers import LlamaTokenizer, AdamW
from data_processor import MoleculeProcessor
from modeling_mechgraph import MechGraphModel
from tqdm import tqdm

# --- Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LLM_PATH = "meta-llama/Llama-2-7b-hf" # Replace with path to your actual downloaded weights
# Note: You need access to Llama-2 weights, or replace with a model like "mistralai/Mistral-7B-v0.1"

# --- Initialize Processors ---
tokenizer = LlamaTokenizer.from_pretrained(LLM_PATH)
tokenizer.pad_token = tokenizer.eos_token # Ensure padding token is set
mol_processor = MoleculeProcessor()

# --- Data Loading ---
from dataset_loader import MechGraphDataset

# Configuration
STAGE = "alignment" # or "instruction"
DATASET_NAME = "pubchem_10m" # For alignment
PMECHDB_PATH = "pmechdb.json" # For instruction

print(f"Initializing dataset for stage: {STAGE}")
dataset = MechGraphDataset(
    stage=STAGE, 
    dataset_name=DATASET_NAME, 
    dataset_path=PMECHDB_PATH, 
    streaming=True
)

# Graph DataLoader
# Note: For IterableDataset, we don't use shuffle=True
graph_loader = GraphDataLoader(dataset, batch_size=2)

# --- Initialize Model ---
model = MechGraphModel(llm_path=LLM_PATH, freeze_llm=True).to(device)
optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

# --- Training Loop Skeleton ---
model.train()
print("Starting training loop...")

for epoch in range(2):
    # Iterate through graph batches
    for i, batch_data in enumerate(tqdm(graph_loader)):
        # batch_data is a list of (graph, text) tuples if using standard DataLoader with collate_fn?
        # No, PyG DataLoader collates graphs into a Batch object.
        # But our dataset yields (graph, text). PyG DataLoader might struggle with tuples.
        # We need a custom collate or handle it.
        
        # Actually, PyG DataLoader expects a list of Data objects.
        # If we yield (graph, text), PyG DataLoader will try to collate them.
        # It will create a Batch object for graphs and a list for texts.
        
        graph_batch = batch_data[0].to(device)
        text_batch = batch_data[1]
        
        # Prepare text prompts
        prompts = []
        for text in text_batch:
            if STAGE == "alignment":
                prompt = f"Molecule Structure: [GRAPH_TOKEN]\nDescription: {text}{tokenizer.eos_token}"
            else:
                prompt = f"Reactant Structure: [GRAPH_TOKEN]\nPredict the reaction mechanism:\n{text}{tokenizer.eos_token}"
            prompts.append(prompt)

        # Tokenize text
        text_inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(device)
        
        labels = text_inputs.input_ids.clone()

        optimizer.zero_grad()
        
        # Forward Pass
        loss, logits = model(
            graph_batch=graph_batch,
            text_input_ids=text_inputs.input_ids,
            text_attention_mask=text_inputs.attention_mask,
            labels=labels
        )
        
        print(f"Epoch {epoch}, Step {i}, Loss: {loss.item()}")
        
        # Backward Pass
        loss.backward()
        optimizer.step()

print("Training complete.")
