import torch, math
import torch.nn as nn
import numpy as np
from spikingjelly.activation_based import neuron, layer, functional, surrogate
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. 기존 HfO2 물리 모델 및 네트워크 정의 (T=4, Res=16 기준)
class HfO2_Device: NL_LTP = 2.4; NOISE_SIGMA = 0.05

class RRAM_Linear_Universal(nn.Linear):
    def __init__(self, in_features, out_features, res_steps=16, mode='Noise_Aware'):
        super().__init__(in_features, out_features, bias=False)
        self.res_steps = res_steps; self.mode = mode
        nn.init.uniform_(self.weight, -0.8, 0.8)
        self.dynamic_scale = np.sqrt(2.0 / in_features) * 4.5
        self.norm_factor = 1.0 - math.exp(-HfO2_Device.NL_LTP)

    def apply_physics(self, w):
        w_clipped = torch.clamp(w, -1.0, 1.0)
        w_pos, w_neg = torch.clamp(w_clipped, min=0), torch.clamp(-w_clipped, min=0)
        w_pos_q = w_pos + (torch.round(w_pos * self.res_steps) / self.res_steps - w_pos).detach()
        w_neg_q = w_neg + (torch.round(w_neg * self.res_steps) / self.res_steps - w_neg).detach()
        w_pos_phys = (1.0 - torch.exp(-HfO2_Device.NL_LTP * w_pos_q)) / self.norm_factor
        w_neg_phys = (1.0 - torch.exp(-HfO2_Device.NL_LTP * w_neg_q)) / self.norm_factor
        if self.mode == 'Noise_Aware' and self.training:
            w_pos_phys = torch.clamp(w_pos_phys + torch.randn_like(w_pos_phys) * HfO2_Device.NOISE_SIGMA, 0.0, 1.0)
            w_neg_phys = torch.clamp(w_neg_phys + torch.randn_like(w_neg_phys) * HfO2_Device.NOISE_SIGMA, 0.0, 1.0)
        return (w_pos_phys - w_neg_phys) * self.dynamic_scale

    def forward(self, x): return nn.functional.linear(x, self.apply_physics(self.weight))

class Universal_SNN(nn.Module):
    def __init__(self, res_steps=16, mode='Noise_Aware'):
        super().__init__()
        self.model = nn.Sequential(
            layer.Flatten(),
            RRAM_Linear_Universal(784, 128, res_steps, mode),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.Sigmoid(), detach_reset=True),
            RRAM_Linear_Universal(128, 10, res_steps, mode),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.Sigmoid(), detach_reset=True)
        )
    def forward(self, x): return self.model(x)

# 2. 단일 시드 고속 학습 (로컬 CPU/GPU 자동 감지, 15 에폭)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"연산 장치: {device} (단일 모델 고속 학습 시작)")

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_loader = DataLoader(datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=256, shuffle=True)
test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), batch_size=1, shuffle=False)

model = Universal_SNN(res_steps=16, mode='Noise_Aware').to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
criterion = nn.CrossEntropyLoss()

for epoch in range(15):
    model.train()
    for img, label in train_loader:
        img, label = img.to(device), label.to(device)
        optimizer.zero_grad()
        out_fr = sum(model(img) for _ in range(4)) # T=4
        loss = criterion(out_fr / 4, label)
        loss.backward(); optimizer.step(); functional.reset_net(model)
    print(f"Epoch {epoch+1}/15 완료")

# 3. 두 번째 레이어(128->10) 가중치 추출 및 8-bit 양자화 (Q2.6 포맷: x64)
model.eval()
with torch.no_grad():
    phys_w = model.model[3].apply_physics(model.model[3].weight).cpu().numpy() # shape: (10, 128)
    quant_w = np.clip(np.round(phys_w * 64), -128, 127).astype(np.int8)

    # Vivado 시뮬레이터용 .mem 파일 저장 (in_idx 0~127 순서대로 각각 10개 출력 가중치 기록)
    with open("weights_128x10.mem", "w") as f:
        for in_idx in range(128):
            for out_idx in range(10):
                val = int(quant_w[out_idx, in_idx]) & 0xFF # 2의 보수 8-bit Hex 변환
                f.write(f"{val:02X}\n")

    # 테스트 이미지 1장에 대한 첫 번째 레이어 통과 스파이크(128개 x T=4) 추출
    img, label = next(iter(test_loader))
    img = img.to(device)
    functional.reset_net(model)
    with open("test_spikes.mem", "w") as f:
        for t in range(4):
            x = model.model[0](img)
            x = model.model[1](x)
            spikes_128 = model.model[2](x).squeeze().cpu().numpy().astype(int) # 0 또는 1 (128개)
            # 128비트를 32비트 16진수 4줄로 묶어서 저장
            for chunk in range(4):
                bits = spikes_128[chunk*32 : (chunk+1)*32]
                uint_val = sum(int(b) << i for i, b in enumerate(bits))
                f.write(f"{uint_val:08X}\n")
    print(f"추출 완료! 테스트 샘플 실제 정답 라벨: {label.item()}")