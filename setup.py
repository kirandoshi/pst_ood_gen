from setuptools import setup, find_packages


with open('README.md') as f:
    readme = f.read()

with open('LICENSE') as f:
    license = f.read()

setup(
    name='ood_gen',
    version='0.1.0',
    description='Package for exploring ood_gen problems.',
    long_description=readme,
    author='Kiran Doshi',
    author_email='kiran.doshi@inf.ethz.ch',
    license=license,
    packages=find_packages(exclude=('tests', 'venv'))
)
