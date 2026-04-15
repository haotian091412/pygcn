from setuptools import setup
from setuptools import find_packages

setup(name='pygcn',
      version='0.2',
      description='Graph Convolutional Networks in TensorFlow',
      author='Thomas Kipf',
      author_email='thomas.kipf@gmail.com',
      url='https://tkipf.github.io',
      download_url='https://github.com/tkipf/pygcn',
      license='MIT',
      install_requires=['numpy',
                        'tensorflow>=2.0',
                        'scipy',
                        'matplotlib',
                        'networkx'
                        ],
      package_data={'pygcn': ['README.md']},
      packages=find_packages())