import argparse


def parse():
    '''
    Add arguments.
    '''
    parser = argparse.ArgumentParser(
        description='Bird-Species-Classification-Using-Transfer-Learning')

    parser.add_argument('--root_dir', type=str,
                        default='../dataset', help='root directory of dataset')
    parser.add_argument('--output_dir', type=str,
                        default='../checkpoints/', help='directory of saved checkpoints')
    parser.add_argument('--num_epochs', type=int,
                        default=200, help='number of epochs')
    parser.add_argument('--D', type=int,
                        default=6, help='number of dilated convolutional layer')
    parser.add_argument('--C', type=int,
                        default=64, help='kernel size of convolutional layer')
    parser.add_argument('--plot', type=bool, default=False,
                        help='plot loss during training or not')
    parser.add_argument('--model', type=str, default='dudncnn',
                        help='dncnn, udncnn, or dudncnn')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='learning rate for training')
    parser.add_argument('--image_size', type=tuple, default=(480, 640),
                        help='size of training images (height, width)')
    parser.add_argument('--test_image_size', type=tuple, default=(480, 640),
                        help='size of test images (height, width)')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--sigma', type=int, default=30,
                        help='noise standard deviation for 14-bit images')
    parser.add_argument('--bit_depth', type=int, default=14,
                        help='bit depth of infrared images')

    return parser.parse_args()


class Args():
    '''
    For jupyter notebook
    '''

    def __init__(self):
        self.root_dir = '../dataset/BSDS300/images'
        self.output_dir = '../checkpoints/'
        self.num_epochs = 200
        self.D = 6
        self.C = 64
        self.plot = False
        self.model = 'dudncnn'
        self.lr = 1e-3
        self.image_size = (180, 180)
        self.test_image_size = (320, 320)
        self.batch_size = 4
        self.sigma = 30
