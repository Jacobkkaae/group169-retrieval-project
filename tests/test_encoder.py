import torch
from transformers import BertConfig, BertModel
from src.retrievers.models.encoder import TransformerEncoder


TOLERANCE = 1e-4


def compare(bert_model, n_layers, n_heads, emb_dim, feed_forward_dim, max_token_len, sequence_length=24):
    bert_model.eval()

    encoder = TransformerEncoder(n_layers=n_layers, n_heads=n_heads, emb_dim=emb_dim, feed_forward_dim=feed_forward_dim,
                                  pooling='cls', max_token_len=max_token_len, device='cpu')
    encoder.load_pretrained_weights(bert_model)
    encoder.eval()

    torch.manual_seed(0)
    input_ids = torch.randint(1, 30522, (3, sequence_length))
    attention_mask = torch.ones(3, sequence_length, dtype=torch.long)
    attention_mask[1, 15:] = 0
    attention_mask[2, 5:] = 0
    input_ids[attention_mask == 0] = 0

    with torch.no_grad():
        bert_output = bert_model(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
        our_hidden, our_attention_weights = encoder.encode(input_ids, attention_mask, return_attention_weights=True)

    real_tokens = attention_mask == 1

    hidden_difference = (our_hidden[real_tokens] - bert_output.last_hidden_state[real_tokens]).abs().max().item()
    print(f'Max hidden state difference: {hidden_difference:.2e}')
    assert hidden_difference < TOLERANCE

    for i in range(n_layers):
        attention_difference = (our_attention_weights[i] - bert_output.attentions[i]).transpose(1, 2)[real_tokens].abs().max().item()
        assert attention_difference < TOLERANCE, f'Layer {i} attention differs by {attention_difference:.2e}'


def test_small_random_bert():
    torch.manual_seed(42)
    config = BertConfig(hidden_size=64, num_hidden_layers=3, num_attention_heads=4, intermediate_size=128,
                        max_position_embeddings=64, attn_implementation='eager')
    compare(BertModel(config), n_layers=3, n_heads=4, emb_dim=64, feed_forward_dim=128, max_token_len=64)


def test_bert_base_uncased():
    bert_model = BertModel.from_pretrained('bert-base-uncased', attn_implementation='eager')
    compare(bert_model, n_layers=12, n_heads=12, emb_dim=768, feed_forward_dim=3072, max_token_len=512, sequence_length=64)


if __name__ == '__main__':
    test_small_random_bert()
    print('Small random BERT: OK')
    test_bert_base_uncased()
    print('bert-base-uncased: OK')
