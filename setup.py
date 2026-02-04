from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'goal_reaching'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'), glob('gazebo/worlds/*.world')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Nahom',
    maintainer_email='your.email@example.com',
    description='Goal Reaching with Obstacle Avoidance using Deep Reinforcement Learning',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'train = scripts.train:main',
            'evaluate = scripts.evaluate:main',
        ],
    },
)
