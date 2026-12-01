# data/prepare_beauty.py
import ast
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# -------------------------
# 1. 解析 Amazon Beauty 数据
# -------------------------
def load_beauty_data(raw_dir: Path):
    reviews_path = raw_dir / "reviews_Beauty_5.json.gz"
    meta_path = raw_dir / "meta_Beauty.json.gz"

    user_hist = defaultdict(list)
    active_items = set()

    print("Loading reviews...")
    with gzip.open(reviews_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            uid, iid, ts = row["reviewerID"], row["asin"], row["unixReviewTime"]
            user_hist[uid].append((ts, iid))
            active_items.add(iid)

    # 按时间排序并去重相邻重复
    sorted_users = {}
    for uid, seq in user_hist.items():
        seq.sort(key=lambda x: x[0])
        sorted_users[uid] = [iid for _, iid in seq]

    print("Loading metadata...")
    item_texts = {}
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            # meta_Beauty 是 Python dict 字面量格式
            row = ast.literal_eval(line)
            iid = row.get("asin")
            if iid not in active_items:
                continue
            title = row.get("title", "").strip()
            brand = row.get("brand", "").strip()
            cats = row.get("categories", [[]])
            cat_str = " > ".join(cats[0]) if cats and cats[0] else ""
            price = f"${row['price']}" if "price" in row else ""
            parts = [p for p in [title, f"Brand: {brand}" if brand else "", cat_str, price] if p]
            item_texts[iid] = " | ".join(parts) if parts else f"Beauty Product {iid}"

    # 兜底缺失 metadata 的物品
    for iid in active_items:
        item_texts.setdefault(iid, f"Beauty Product {iid}")

    item_ids = sorted(list(active_items))
    print(f"Loaded {len(sorted_users)} users, {len(item_ids)} items.")
    return sorted_users, item_ids, item_texts


# -------------------------
# 2. 提取大模型文本向量（带缓存）
# -------------------------
def extract_embeddings(
    item_ids: list[str],
    item_texts: dict[str, str],
    out_dir: Path,
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 32,
):
    emb_file = out_dir / "item_embs.npy"
    if emb_file.exists():
        print(f"Found cached embeddings at {emb_file}, loading...")
        return np.load(emb_file)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Encoding {len(item_ids)} items with {model_name} on {device}...")
    model = SentenceTransformer(model_name, device=device)
    texts = [item_texts[iid] for iid in item_ids]

    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.save(emb_file, embs)
    print(f"Saved embeddings {embs.shape} to {emb_file}")
    return embs


# -------------------------
# 3. 3层 RQ-VAE + 第4层冲突消解
# -------------------------
class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int = 256, embedding_dim: int = 64, beta: float = 0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    @torch.no_grad()
    def init_with_kmeans(self, z: torch.Tensor):
        km = KMeans(n_clusters=self.num_embeddings, n_init=3, random_state=42)
        km.fit(z.cpu().numpy())
        self.embedding.weight.copy_(torch.tensor(km.cluster_centers_, dtype=z.dtype, device=z.device))

    def forward(self, z: torch.Tensor):
        dist = (
            torch.sum(z ** 2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(z, self.embedding.weight.t())
        )
        indices = torch.argmin(dist, dim=1)
        z_q = self.embedding(indices)
        loss = F.mse_loss(z_q.detach(), z) * self.beta + F.mse_loss(z_q, z.detach())
        z_q = z + (z_q - z).detach()
        return z_q, loss, indices


class RQVAE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 512, latent_dim: int = 64,
                 num_layers: int = 3, codebook_size: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.quantizers = nn.ModuleList([
            VectorQuantizer(codebook_size, latent_dim) for _ in range(num_layers)
        ])
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    @torch.no_grad()
    def init_codebooks(self, x: torch.Tensor):
        residual = self.encoder(x)
        for vq in self.quantizers:
            vq.init_with_kmeans(residual)
            z_q, _, _ = vq(residual)
            residual = residual - z_q

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        residual = z
        z_q_sum = torch.zeros_like(z)
        vq_loss = 0.0
        all_indices = []
        for vq in self.quantizers:
            z_q, loss, indices = vq(residual)
            residual = residual - z_q
            z_q_sum = z_q_sum + z_q
            vq_loss = vq_loss + loss
            all_indices.append(indices)
        x_recon = self.decoder(z_q_sum)
        return x_recon, F.mse_loss(x_recon, x) + vq_loss, torch.stack(all_indices, dim=1)


def train_rqvae_and_assign(
    embs: np.ndarray,
    item_ids: list[str],
    item_texts: dict[str, str],
    out_dir: Path,
    epochs: int = 50,
    batch_size: int = 256,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_tensor = torch.tensor(embs, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch_size, shuffle=True)

    model = RQVAE(in_dim=embs.shape[1], codebook_size=256).to(device)
    print("Initializing RQ-VAE codebooks with K-Means...")
    model.init_codebooks(x_tensor.to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad()
            _, loss, _ = model(bx)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        if epoch % 10 == 0 or epoch == 1:
            print(f"[RQ-VAE Epoch {epoch:02d}/{epochs}] loss={total_loss / len(x_tensor):.5f}")

    # 推理 + 第4层冲突消解
    model.eval()
    all_codes = []
    with torch.no_grad():
        for i in range(0, len(x_tensor), batch_size):
            _, _, codes = model(x_tensor[i : i + batch_size].to(device))
            all_codes.append(codes.cpu().numpy())
    all_codes = np.concatenate(all_codes, axis=0)

    prefix_counter = defaultdict(int)
    item2sid, sid2text = {}, {}
    max_d = 0
    for iid, (c1, c2, c3) in zip(item_ids, all_codes):
        prefix = (int(c1), int(c2), int(c3))
        d = prefix_counter[prefix]
        prefix_counter[prefix] += 1
        max_d = max(max_d, d)
        sid = f"<a_{c1}><b_{c2}><c_{c3}><d_{d}>"
        item2sid[iid] = sid
        sid2text[sid] = item_texts[iid]

    (out_dir / "item2sid.json").write_text(json.dumps(item2sid, ensure_ascii=False, indent=2))
    (out_dir / "sid2text.json").write_text(json.dumps(sid2text, ensure_ascii=False, indent=2))
    torch.save(model.state_dict(), out_dir / "rqvae.pt")
    print(f"RQ-VAE done! Unique prefixes={len(prefix_counter)}/{len(item_ids)}, max_collision(d_max)={max_d}")
    return item2sid


# -------------------------
# 4. 切分多轮 Episode (train / test)
# -------------------------
def build_episodes(
    user_hist: dict[str, list[str]],
    item2sid: dict[str, str],
    out_dir: Path,
    init_hist_len: int = 2,
    num_turns: int = 4,
    test_ratio: float = 0.1,
):
    min_len = init_hist_len + num_turns
    episodes = []
    for uid, items in user_hist.items():
        sids = [item2sid[i] for i in items if i in item2sid]
        if len(sids) < min_len:
            continue
        # 取最近的 min_len 条交互
        seq = sids[-min_len:]
        turns = []
        for t in range(num_turns):
            # 第 t 轮的触发项为最近 2 个已交互物品，目标为下一个真实物品
            idx = init_hist_len + t
            turns.append({
                "turn": t + 1,
                "recent_sids": seq[idx - 2 : idx],
                "target_sid": seq[idx],
            })
        episodes.append({"user_id": uid, "turns": turns})

    rng = np.random.default_rng(42)
    rng.shuffle(episodes)
    split = int(len(episodes) * (1 - test_ratio))
    train_eps, test_eps = episodes[:split], episodes[split:]

    for name, data in [("train_episodes.jsonl", train_eps), ("test_episodes.jsonl", test_eps)]:
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for ep in data:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    print(f"Built episodes (min_len={min_len}): train={len(train_eps)}, test={len(test_eps)}")


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    out_dir = Path("outputs/beauty")
    out_dir.mkdir(parents=True, exist_ok=True)

    user_hist, item_ids, item_texts = load_beauty_data(raw_dir)
    embs = extract_embeddings(item_ids, item_texts, out_dir, model_name="/root/autodl-tmp/models/bge-m3", batch_size=32)
    item2sid = train_rqvae_and_assign(embs, item_ids, item_texts, out_dir, epochs=50)
    build_episodes(user_hist, item2sid, out_dir, init_hist_len=2, num_turns=4)