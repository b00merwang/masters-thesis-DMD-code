"""Code 157h: the diffusion model's U-Net trained without any noise, to separate what the network does from what the noise
removal does. This is train157.py itself (same network, data, optimizer, learning-rate schedule, averaged weights and
checkpoints) with one change, the loss: the network sees the two past saves, its inputs for the noisy sample and the noise
level are zero, and it learns the change to the next save directly. One network call makes one save of a forecast.
Usage: python train157h.py --lr 2e-4 --steps 200000 --seed 1 --out runs157h/lr2e-4_200k_s1"""
import train157
from model import EDM


class Direct(EDM):
    def forward(self, cond):
        """standardized change to the next save, from the two standardized past saves"""
        return self.net(cond.new_zeros(cond.shape[0], 2, *cond.shape[2:]), cond, cond.new_zeros(cond.shape[0]))

    def loss(self, target, cond):
        return ((self(cond) - target) ** 2).mean()


if __name__ == "__main__":
    train157.EDM = Direct
    train157.main()
