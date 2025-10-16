from setuptools import setup, find_packages

setup(
    name='ml_project',
    version='1.0',
    author='Viswaeswaar Reddy Vissu',
    packages=find_packages(),
    install_requires=[
        'flask',
        'numpy',
        'pandas',
        'scikit-learn',
        'matplotlib',
        'seaborn',
    ],
)
