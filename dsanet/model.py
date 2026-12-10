from collections import OrderedDict
import torch
import torch.nn.functional as F
from torch import nn
from functools import partial
from torch.nn.init import trunc_normal_
from clip import clip
from utils.layers import GraphConvolution, DistanceAdj
from utils.adapter_modules import SimpleAdapter, SimpleProj
from utils.descriptions import DESCRIPTIONS_ORI, DESCRIPTIONS_ORI_XD, DESCRIPTIONS_ORI_MSAD
from utils.dnp_vision_transformer import Aggregation_Block, Prototype_Block


# 自訂 LayerNorm：先將輸入轉成 float32 做正規化，避免混合精度下型別問題
# 這樣可以在 CLIP 特徵空間與其他模組中保持穩定。
class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


# QuickGELU 激活函數，常用於 CLIP 類型的 Transformer 架構中
class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


# 單一 Transformer block，包含自注意力模組與 MLP 殘差連接
class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        # 自注意力層：依序處理 query, key, value，利用多頭注意力捕捉長序列全域關聯
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor):
        # 將 padding mask 轉成布林型別並移到同一裝置，避免 GPU/CPU 不一致問題
        padding_mask = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        self.attn_mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=padding_mask, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        # x 是 (token_seq, padding_mask) 的雙元組，先做注意力 residual，再做 MLP residual
        x, padding_mask = x
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return (x, padding_mask)


# 由多個 ResidualAttentionBlock 組合而成的 Transformer 編碼器
class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)
    
# 交叉注意力模組：讓 query 特徵從 key/value 特徵中汲取資訊，作為多模態特徵融合的核心
class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, query_feat, key_value_feat):
        # 以 query_feat 作為主體，從 key_value_feat 中計算 cross-attention
        attn_output, _ = self.cross_attn(query=query_feat, key=key_value_feat, value=key_value_feat)
        x = self.ln1(query_feat + attn_output)

        ffn_output = self.ffn(x)
        out = self.ln2(x + ffn_output)
        return out

# 多層交叉注意力堆疊，提升跨模態特徵融合的表現
class CrossModalFusionTransformer(nn.Module):
    def __init__(self, embed_dim=512, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            CrossAttentionBlock(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, query_feat, key_value_feat):
        x = query_feat
        for layer in self.layers:
            x = layer(query_feat=x, key_value_feat=key_value_feat)
        return x
    
# 針對 CLIP 文本特徵做適配器調整，讓描述文本特徵更適合 anomaly detection 需求
class CLIP_Adapter(nn.Module):
    def __init__(self, clipmodel, device, text_adapt_until=3, t_w=0.1):
        super(CLIP_Adapter, self).__init__()
        self.clipmodel = clipmodel
        self.text_adapt_until = text_adapt_until
        self.t_w = t_w
        self.device = device

        # 前幾層使用 SimpleAdapter 進行輕量微調，最後再透過投影層調整特徵空間
        self.text_adapter = nn.ModuleList(
            [SimpleAdapter(512, 512) for _ in range(text_adapt_until)] +
            [SimpleProj(512, 512, relu=True)]
        )

        self._init_weights_()

    def _init_weights_(self):
        for p in self.text_adapter.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode_text(self, text, adapt_text=True):
        if not adapt_text:
            return self.clipmodel.encode_text(text)

        cast_dtype = self.clipmodel.token_embedding.weight.dtype

        x = self.clipmodel.token_embedding(text).to(cast_dtype) 

        x = x + self.clipmodel.positional_embedding.to(cast_dtype)
        x = x.permute(1, 0, 2) 

        for i in range(len(self.clipmodel.transformer.resblocks)):
            x = self.clipmodel.transformer.resblocks[i](x)
            if i < self.text_adapt_until:
                adapt_out = self.text_adapter[i](x)
                adapt_out = (
                    adapt_out * x.norm(dim=-1, keepdim=True) /
                    (adapt_out.norm(dim=-1, keepdim=True) + 1e-6)
                )
                x = self.t_w * adapt_out + (1 - self.t_w) * x

        x = x.permute(1, 0, 2)
        x = self.clipmodel.ln_final(x)
        eot_indices = text.argmax(dim=-1)
        x = x[torch.arange(x.shape[0]), eot_indices]
        x = self.text_adapter[-1](x)

        return x

# SGNM（Self-Guided Normality Modeling）：
# 以較可能正常的幀作為參考，建立動態正常樣本原型，並用於重建與異常檢測。
class SGNM(nn.Module):
    def __init__(self, feature_dim=512, num_prototypes=64, num_heads=8, 
                 extractor_depth=1, decoder_depth=8, normal_selection_ratio=0.125):
        super().__init__()

        self.normal_selection_ratio = normal_selection_ratio
        # 學習到的 video-level prototype，作為正常樣本分布的代表
        self.video_prototypes = nn.Parameter(torch.randn(num_prototypes, feature_dim))
        self.dnp_extractor = nn.ModuleList([
            Aggregation_Block(
                dim=feature_dim, num_heads=num_heads, mlp_ratio=4.,
                qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8)
            ) for _ in range(extractor_depth)
        ])

        # 單獨的 bottleneck 和 decoder，將正常樣本特徵重建回去
        self.bottleneck = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(feature_dim, feature_dim * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(feature_dim * 4, feature_dim))
        ]))

        self.decoder = nn.ModuleList([
            Prototype_Block(
                dim=feature_dim, num_heads=num_heads, mlp_ratio=4.,
                qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8)
            ) for _ in range(decoder_depth)
        ])

    def gather_loss(self, query, keys):
        # 以 cosine distance 衡量 query 與正常 prototype 之間的接近程度
        distribution = 1. - F.cosine_similarity(query.unsqueeze(2), keys.unsqueeze(1), dim=-1)
        distance, _ = torch.min(distribution, dim=2)
        gather_loss = distance.mean()
        return gather_loss

    def forward(self, visual_features, logits1, normal_selection_ratio=0.125):
        # 依照異常分數挑選相對正常的幀，作為後續動態正常模式的建立樣本
        normal_selection_ratio = self.normal_selection_ratio
        B, N, D = visual_features.shape

        with torch.no_grad():
            anomaly_scores = torch.sigmoid(logits1.squeeze(-1))
            num_normal_frames = int(N * normal_selection_ratio)
            _, indices = torch.topk(anomaly_scores, k=N, largest=False, dim=1)
            normal_indices = indices[:, :num_normal_frames]

            selected_normal_features = torch.gather(
                visual_features, 1,
                normal_indices.unsqueeze(-1).expand(-1, -1, D)
            )

        agg_prototype = self.video_prototypes.unsqueeze(0).expand(B, -1, -1)

        for blk in self.dnp_extractor:
            agg_prototype = blk(agg_prototype, selected_normal_features)

        dynamic_normal_patterns = agg_prototype

        g_loss = self.gather_loss(selected_normal_features, dynamic_normal_patterns)

        bottleneck_features = visual_features
        for blk in self.bottleneck:
            bottleneck_features = blk(bottleneck_features)
        reconstructed_features = bottleneck_features
        for blk in self.decoder:
            reconstructed_features = blk(reconstructed_features, dynamic_normal_patterns)

        return reconstructed_features, g_loss

# DSANet 主模型：
# 1) 使用時序 Transformer 捕捉視訊幀間關聯
# 2) 透過圖卷積建模空間/時間結構
# 3) 結合 CLIP 文本語義與動態正常模式，進行異常偵測
class DSANet(nn.Module):
    def __init__(self,
                 num_class: int,
                 embed_dim: int,
                 visual_length: int,
                 visual_width: int,
                 visual_head: int,
                 visual_layers: int,
                 attn_window: int,
                 prompt_prefix: int,
                 prompt_postfix: int,
                 args,
                 device):
        super().__init__()

        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = prompt_prefix
        self.prompt_postfix = prompt_postfix
        self.device = device

        self.temporal = Transformer(
            width=visual_width,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(visual_width / 2)
        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj()
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        self.clipmodel, _ = clip.load("ViT-B/16", device)
        for clip_param in self.clipmodel.parameters():
            clip_param.requires_grad = False


        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)

        self.clip_adapter = CLIP_Adapter(self.clipmodel, self.device, args.text_adapt_until, args.t_w)

        self.video_anomaly_refiner = SGNM(
            feature_dim=visual_width,
            num_prototypes=args.num_prototypes,
            num_heads=8,
            extractor_depth=1,
            decoder_depth=args.decoder_depth,
            normal_selection_ratio=args.normal_selection_ratio
        )

        self._text_features_cache = None

        self.initialize_parameters()

    def initialize_parameters(self):
        # 位置編碼初始化為小雜訊，避免過大值破壞訓練穩定性
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

        # 只對可訓練模組做初始化，包括動態正常原型模組
        trainable_modules = nn.ModuleList([self.video_anomaly_refiner])
        for m in trainable_modules.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def build_attention_mask(self, attn_window):
        # 權限遮罩用來限制每個 frame 只看屬於同一局部窗口內的訊息，減少長序列過度依賴
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0

        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def encode_video(self, images, padding_mask, lengths):
        # 將 batch 形式的影片 frames 轉為 time-first 格式，並加入 frame position embedding
        images = images.to(torch.float)
        position_ids = torch.arange(self.visual_length, device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images = images.permute(1, 0, 2) + frame_position_embeddings

        # 時序 Transformer 先做跨幀語義建模
        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)

        # 計算影片圖結構 adjacency，透過 GraphConv 建模不同幀間的關係
        adj = self.adj4(x, lengths)
        disadj = self.disAdj(x.shape[0], x.shape[1])
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)

        return x

    def get_text_features(self, text):
        if not self.training and self._text_features_cache is not None:
            return self._text_features_cache

        category_features = []
        # if len(text) == 14:
        #     DESCRIPTIONS = DESCRIPTIONS_ORI
        # elif len(text) == 12:
        #     DESCRIPTIONS = DESCRIPTIONS_ORI_MSAD
        # else:
        #     DESCRIPTIONS = DESCRIPTIONS_ORI_XD
        # for class_name, descriptions in DESCRIPTIONS.items():
        for descriptions in text:
            tokens = clip.tokenize(descriptions).to(self.device)

            text_features = self.clip_adapter.encode_text(tokens)
            mean_feature = text_features.mean(dim=0)
            mean_feature = mean_feature / mean_feature.norm()
            category_features.append(mean_feature)
        text_features_ori = torch.stack(category_features, dim=0)

        if not self.training:
            self._text_features_cache = text_features_ori
            
        return text_features_ori

    def forward(self, visual, padding_mask, text, lengths, DNP_use, scale = 10):
        # 1) 先將影片特徵編碼成時間序列表示
        visual_features = self.encode_video(visual, padding_mask, lengths)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))

        # 2) 取出描述文本的 CLIP 特徵，作為語義參考
        text_features_ori = self.get_text_features(text)

        # 3) 利用異常分數導向的 attention，將文本與視覺特徵融合
        text_features = text_features_ori
        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ visual_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        # 4) 計算視覺特徵與文本特徵的對比 logits，形成語義相似度打分
        visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07

        # 5) 依異常機率分別推導 anomaly / normal 的加權特徵，再與文本做對比
        logits = torch.sigmoid(logits1)
        abn_logits = (scale * logits).exp() - 1
        abn_logits = F.normalize(abn_logits, p=1, dim=1)
        nor_logits = (scale * (1. - logits)).exp() - 1
        nor_logits = F.normalize(nor_logits, p=1, dim=1)

        abn_feat = torch.matmul(abn_logits.permute(0, 2, 1), visual_features)
        abn_feat_ori = abn_feat
        nor_feat = torch.matmul(nor_logits.permute(0, 2, 1), visual_features)
        nor_feat_ori = nor_feat

        nor_text_features = text_features_ori.unsqueeze(0)
        nor_text_features = nor_text_features.expand(abn_feat.shape[0], nor_text_features.shape[1], nor_text_features.shape[2])

        nor_text_features_norm = nor_text_features / nor_text_features.norm(dim=-1, keepdim=True)
        nor_text_features_norm = nor_text_features_norm.permute(0, 2, 1)
        nor_visual_features_norm = nor_feat_ori / nor_feat_ori.norm(dim=-1, keepdim=True)
        abn_visual_features_norm = abn_feat_ori / abn_feat_ori.norm(dim=-1, keepdim=True)
        logits3 = abn_visual_features_norm @ nor_text_features_norm.type(abn_visual_features_norm.dtype) / 0.07
        logits4 = nor_visual_features_norm @ nor_text_features_norm.type(nor_visual_features_norm.dtype) / 0.07

        # 6) 若啟用 DNP（Dynamic Normality Prototype），額外輸出重建特徵與 gather loss
        if DNP_use:
            DNP = {}
            reconstructed_features, g_loss = self.video_anomaly_refiner(visual_features, logits1)
            DNP['reconstructed_features'] = reconstructed_features
            DNP['g_loss'] = g_loss
            DNP['original_features'] = visual_features
            return text_features_ori, logits1, logits2, logits3, logits4, DNP
        else:
            return text_features_ori, logits1, logits2, logits3, logits4