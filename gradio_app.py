import torch
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr
from torchsummary import summary
from torchvision.models import efficientnet_b4
import torch


classes = [
    "acc_long_600_mg",
    "advil_ultra_forte",
    "akineton_2_mg",
    "algoflex_forte_dolo_400_mg",
    "algoflex_rapid_400_mg",
    "algopyrin_500_mg",
    "ambroxol_egis_30_mg",
    "apranax_550_mg",
    "aspirin_ultra_500_mg",
    "atoris_20_mg",
    "atorvastatin_teva_20_mg",
    "betaloc_50_mg",
    "bila_git",
    "c_vitamin_teva_500_mg",
    "calci_kid",
    "cataflam_50_mg",
    "cataflam_dolo_25_mg",
    "cetirizin_10_mg",
    "cold_fx",
    "coldrex",
    "concor_10_mg",
    "concor_5_mg",
    "condrosulf_800_mg",
    "controloc_20_mg",
    "covercard_plus_10_mg_2_5_mg_5_mg",
    "coverex_4_mg",
    "diclopram_75-mg_20-mg",
    "dorithricin_mentol",
    "dulsevia_60_mg",
    "enterol_250_mg",
    "favipiravir_meditop_200_mg",
    "ibumax_400_mg",
    "jutavit_c_vitamin",
    "jutavit_cink",
    "kalcium_magnezium_cink",
    "kalium_r",
    "koleszterin_kontroll",
    "lactamed",
    "lactiv_plus",
    "laresin_10_mg",
    "letrox_50_mikrogramm",
    "lordestin_5_mg",
    "merckformin_xr_1000_mg",
    "meridian",
    "metothyrin_10_mg",
    "mezym_forte_10_000_egyseg",
    "milgamma",
    "milurit_300_mg",
    "naprosyn_250_mg",
    "narva_sr_1_5_mg_retard",
    "naturland_d_vitamin_forte",
    "nebivolol_sandoz_5_mg",
    "neo_citran",
    "neo_ferro_folgamma_114_mg_0_8_mg",
    "nolpaza_20_mg",
    "normodipine_5_mg",
    "novo_c_plus",
    "nurofen_forte_400_mg",
    "ocutein",
    "olicard_60_mg",
    "quamatel_40_mg",
    "rubophen_500_mg",
    "salazopyrin_en_500_mg",
    "sedatif_pc",
    "semicillin_500_mg",
    "sicor_10_mg",
    "sinupret_forte",
    "strepfen_8_75_mg",
    "strepsils",
    "teva_ambrobene_30_mg",
    "teva_enterobene_2_mg",
    "theospirex_150_mg",
    "tricovel_tricoage45",
    "tritace_5_mg",
    "tritace_hct_5_mg_25_mg",
    "urotrin",
    "urzinol",
    "valeriana_teva",
    "verospiron_25_mg",
    "vita_c",
    "vitamin_d3_fresenius_1000_ne",
    "voltaren_dolo_rapid_25_mg",
    "xeter_20_mg",
    "zadex_60_mg",
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

model = efficientnet_b4(weights="IMAGENET1K_V1")
model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(p=0.4, inplace=True),
    torch.nn.Linear(in_features=1792, out_features=len(classes)),
)
for param in model.parameters():
    param.requires_grad = False

for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(device)

print(model)
summary(model, input_size=(3, 384, 384), device=device)
BEST_WEIGHTS = r"exp\exp3\weights\best.pt"
model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=device))
model.eval()


transform = transforms.Compose(
    [
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def predict(image):
    img = Image.fromarray(image).convert("RGB")
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img.to(device))
        probs = torch.softmax(outputs, dim=1)[0]
    top5_prob, top5_idx = torch.topk(probs, 5)
    results = {classes[i]: float(top5_prob[j]) for j, i in enumerate(top5_idx)}
    return results


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Загрузите фото таблетки"),
    outputs=gr.Label(num_top_classes=5, label="Предсказание"),
    title="Классификатор таблеток",
    description="Загрузите фото таблетки, и модель покажет, к какому классу она относится.",
)

if __name__ == "__main__":
    demo.launch()
