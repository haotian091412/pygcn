import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dropout, Input
from pygcn.layers import GraphConvolution


class GCN(Model):
    def __init__(self, nfeat, nhid, nclass, dropout, **kwargs):
        super(GCN, self).__init__(**kwargs)
        self.nfeat = nfeat
        self.nhid = nhid
        self.nclass = nclass
        self.dropout_rate = dropout

        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nclass)
        self.dropout = Dropout(dropout)

    def call(self, inputs, training=None):
        x, adj = inputs
        x = self.gc1([x, adj])
        x = tf.nn.relu(x)
        x = self.dropout(x, training=training)
        x = self.gc2([x, adj])
        return tf.nn.log_softmax(x, axis=1)

    def get_config(self):
        config = super(GCN, self).get_config()
        config.update({
            'nfeat': self.nfeat,
            'nhid': self.nhid,
            'nclass': self.nclass,
            'dropout': self.dropout_rate
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def build_gcn_model(nfeat, nhid, nclass, dropout):
    """
    Build a GCN model using functional API
    """
    x_input = Input(shape=(nfeat,), dtype=tf.float32, name='features')
    adj_input = Input(shape=(None,), dtype=tf.float32, sparse=True, name='adjacency')

    x = GraphConvolution(nfeat, nhid)([x_input, adj_input])
    x = tf.nn.relu(x)
    x = Dropout(dropout)(x)
    x = GraphConvolution(nhid, nclass)([x, adj_input])
    output = tf.nn.log_softmax(x, axis=1)

    model = Model(inputs=[x_input, adj_input], outputs=output)
    return model
