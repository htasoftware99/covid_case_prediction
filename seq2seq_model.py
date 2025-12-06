import torch
import torch.nn as nn

# Encoder: LSTM block that summarizes the input sequence
class Encoder(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers = 1):

        super(Encoder, self).__init__()

        # hidden_dim: size of the hidden state vector produced at each time step
        self.hidden_dim = hidden_dim

        # num_layers: number of stacked LSTM layers
        self.num_layers = num_layers

        # LSTM block
        # input_dim: feature dimension at each time step
        # hidden_dim: size of the LSTM hidden state
        # num_layers: number of LSTM layers
        # batch_first: input format = (batch_size, seq_len, feature_dim)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)

    def forward(self, x):

        # x: input tensor, shape (batch_size, seq_len, input_dim)
        # outputs: LSTM output at all time steps
        outputs, (hidden, cell) = self.lstm(x)

        return hidden, cell  # return the final hidden and cell states for the decoder


# Decoder: produces an output at each time step using the previous step as reference
class Decoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, num_layers = 1):
        super(Decoder, self).__init__()
    
        # size of the hidden state
        self.hidden_dim = hidden_dim

        # number of LSTM layers
        self.num_layers = num_layers

        # Decoder LSTM definition
        self.lstm = nn.LSTM(output_dim, hidden_dim, num_layers, batch_first=True)

        # fully connected layer to map LSTM output to final prediction
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, cell):
        # hidden: previous hidden state
        # cell: previous cell state

        # pass the input through LSTM
        output, (hidden, cell) = self.lstm(input, (hidden, cell))

        # final prediction, shape: (batch_size, 1, output_dim)
        prediction = self.fc_out(output)

        return prediction, hidden, cell 
    

# Seq2Seq Model: Combination of Encoder + Decoder
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device, output_window):
        super(Seq2Seq, self).__init__()

        # encoder: model that summarizes the input sequence
        self.encoder = encoder

        # decoder: model that generates predictions
        self.decoder = decoder

        # device information (CPU / GPU)
        self.device = device

        # number of future time steps to predict (e.g., 7 days ahead)
        self.output_window = output_window

    def forward(self, src, target = None, teacher_forcing_ratio = 0.5):

        """
            src: (batch_size, input_seq_len, output_dim): encoder input
            target: (batch_size, output_seq_len, output_dim): decoder target output
            teacher_forcing_ratio: probability of using the true value instead of the model's prediction
        """ 

        # batch size
        batch_size = src.size(0)

        # output dimension
        output_dim = 1

        # tensor to store all predictions
        outputs = torch.zeros(batch_size, self.output_window, output_dim).to(self.device)

        # Step 1: Get hidden and cell states from the encoder
        hidden, cell = self.encoder(src)

        # Step 2: Initial input to the decoder
        input = torch.zeros(batch_size, 1, output_dim).to(self.device) 

        # Step 3: Generate predictions for output_window number of steps
        for t in range(self.output_window):

            # decoder performs prediction for one time step
            output, hidden, cell = self.decoder(input, hidden, cell)

            outputs[:, t, :] = output.squeeze(1)  # (batch_size, output_dim)

            # apply teacher forcing
            if target is not None and torch.rand(1).item() < teacher_forcing_ratio:
                input = target[:, t].unsqueeze(1)  # (batch_size, 1, 1)
            else:
                input = output  # use model prediction

        return outputs