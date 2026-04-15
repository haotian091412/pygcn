import tensorflow as tf
from tensorflow.keras import layers
import math


class GraphConvolution(layers.Layer):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super(GraphConvolution, self).__init__(**kwargs)
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias

    def build(self, input_shape):
        self.weight = self.add_weight(
            shape=(self.in_features, self.out_features),
            initializer=tf.keras.initializers.GlorotUniform(),
            trainable=True,
            name='kernel'
        )
        if self.use_bias:
            self.bias = self.add_weight(
                shape=(self.out_features,),
                initializer=tf.keras.initializers.Zeros(),
                trainable=True,
                name='bias'
            )
        else:
            self.bias = None
        super(GraphConvolution, self).build(input_shape)

    def call(self, inputs, training=None):
        x, adj = inputs
        support = tf.matmul(x, self.weight)
        output = tf.sparse.sparse_dense_matmul(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def compute_output_shape(self, input_shape):
        return (input_shape[0][0], self.out_features)

    def get_config(self):
        config = super(GraphConvolution, self).get_config()
        config.update({
            'in_features': self.in_features,
            'out_features': self.out_features,
            'bias': self.use_bias
        })
        return config

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'
