import sys
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from model import DSANet
from utils.dataset import MVS1Dataset
from utils.tools import get_batch_mask, get_prompt_text
from utils.mvs1_detectionMAP import getDetectionMAP as dmAP
import mvs1_option

from matplotlib import pyplot as plt
import os


def refine_scores_hierarchical(logits_mlp: torch.Tensor, logits_align: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    epsilon = 1e-12
    total_abnormal_prob = torch.sigmoid(logits_mlp / temp)
    total_normal_prob = 1.0 - total_abnormal_prob
    p_align = F.softmax(logits_align / temp, dim=1)
    p_align_abnormal_only = p_align[:, 1:]

    sum_p_align_abnormal = p_align_abnormal_only.sum(dim=1, keepdim=True)

    abnormal_distribution = p_align_abnormal_only / (sum_p_align_abnormal + epsilon)

    final_abnormal_probs = total_abnormal_prob * abnormal_distribution

    final_probabilities = torch.cat([total_normal_prob, final_abnormal_probs], dim=1)

    return final_probabilities


def test(model, testdataloader, maxlen, prompt_text, gt, gtsegments, gtlabels, DNP_use, args, device, label_map):

    model.to(device)
    model.eval()

    element_logits2_stack = []

    with torch.no_grad():
        for i, item in enumerate(testdataloader):
            visual = item[0].squeeze(0)
            length = item[2]

            length = int(length)
            len_cur = length
            if len_cur < maxlen:
                visual = visual.unsqueeze(0)

            visual = visual.to(device)

            lengths = torch.zeros(int(length / maxlen) + 1)
            for j in range(int(length / maxlen) + 1):
                if j == 0 and length < maxlen:
                    lengths[j] = length
                elif j == 0 and length > maxlen:
                    lengths[j] = maxlen
                    length -= maxlen
                elif length > maxlen:
                    lengths[j] = maxlen
                    length -= maxlen
                else:
                    lengths[j] = length
            lengths = lengths.to(int)
            padding_mask = get_batch_mask(lengths, maxlen).to(device)
            if DNP_use:
                _, logits1, logits2, _, _, _ = model(visual, padding_mask, prompt_text, lengths, DNP_use)
            else:
                _, logits1, logits2, _, _ = model(visual, padding_mask, prompt_text, lengths, DNP_use)
            logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
            logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])

            optimized_probs = refine_scores_hierarchical(logits1[0:len_cur], logits2[0:len_cur], args.temp)
            prob2 = 1 - optimized_probs[:, 0]
            prob1 = torch.sigmoid(logits1[0:len_cur].squeeze(-1))

            if i == 0:
                ap1 = prob1
                ap2 = prob2
            else:
                ap1 = torch.cat([ap1, prob1], dim=0)
                ap2 = torch.cat([ap2, prob2], dim=0)

            element_logits2 = optimized_probs.detach().cpu().numpy()
            element_logits2_stack.append(element_logits2)

            if True :
                # visualize the results
                # 橫軸為 frame index，縱軸為機率值，畫出每個 frame 的異常機率曲線(prob1)，並標註出 ground truth 的異常區間
                prob = torch.sigmoid(logits1[0:len_cur]).detach().cpu().numpy()
                gt_seg = np.zeros(len_cur)
                gt_lb = gtlabels[i]
                if gt_lb[0] != "normal":
                    for j in range(len(gtsegments[i])):
                        gt_seg[gtsegments[i][j][0] : gtsegments[i][j][1]] = 1

                plt.figure(figsize=(12, 6))
                plt.subplot(2, 1, 1)
                plt.plot(gt_seg, label="GT", color="gray")
                plt.ylim(-0.1, 1.1)
                plt.yticks(np.arange(0, 1.1, 0.2))
                plt.legend()
                plt.subplot(2, 1, 2)
                plt.plot(prob, label="Prediction", color="blue")
                plt.ylim(-0.1, 1.1)
                plt.yticks(np.arange(0, 1.1, 0.2))
                plt.legend()
                os.makedirs("results", exist_ok=True)
                plt.savefig(f"results/video_{i}_anomaly_detection.png")
                plt.close()

    ap1 = ap1.cpu().numpy()
    ap2 = ap2.cpu().numpy()
    ap1 = ap1.tolist()
    ap2 = ap2.tolist()
    ROC1 = roc_auc_score(gt, ap1)
    AP1 = average_precision_score(gt, ap1)
    ROC2 = roc_auc_score(gt, ap2)
    AP2 = average_precision_score(gt, ap2)

    print(f"AUC1: {ROC1:.2%}", f" AP1: {AP1:.2%}")
    print(f"AUC2: {ROC2:.2%}", f" AP2: {AP2:.2%}")
    sys.stdout.flush()

    dmap, iou = dmAP(element_logits2_stack, gtsegments, gtlabels, excludeNormal=False, label_map=label_map)
    averageMAP = 0
    for i in range(5):
        print("mAP@{0:.1f} ={1:10.10f}%".format(iou[i], dmap[i]))
        averageMAP += dmap[i]
    averageMAP = averageMAP / (i + 1)
    print("average MAP: {:.2f}".format(averageMAP))

    return ROC1, AP1, 0  # , averageMAP


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = mvs1_option.parser.parse_args()

    label_map = dict(
        {
            "normal": "normal",
            "f01": "slipping and falling",
            "f02": "tripping and falling",
            "f03": "fainting and collapsing",
            "f04": "falling during a postural transition",
        }
    )

    test_dataset = MVS1Dataset(args.visual_length, args.test_list, True, label_map)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    prompt_text = get_prompt_text(label_map)
    gt = np.load(args.gt_path)
    gtsegments = np.load(args.gt_segment_path, allow_pickle=True)
    gtlabels = np.load(args.gt_label_path, allow_pickle=True)

    model = DSANet(
        args.classes_num,
        args.embed_dim,
        args.visual_length,
        args.visual_width,
        args.visual_head,
        args.visual_layers,
        args.attn_window,
        args.prompt_prefix,
        args.prompt_postfix,
        args,
        device,
    )
    model_param = torch.load(args.model_path)
    model.load_state_dict(model_param)

    test(model, test_loader, args.visual_length, prompt_text, gt, gtsegments, gtlabels, args.DNP_use, args, device, label_map)
