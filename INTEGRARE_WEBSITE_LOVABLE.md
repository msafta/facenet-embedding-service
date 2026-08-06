# Integrare Website AsphaltOS → Serviciu Embedding (MobileFaceNet)

Document pentru echipa Lovable (website / HR).  
Serviciul de embedding generează vectorul facial la salvarea / actualizarea pozei de înscriere a angajatului. **Nu** face recunoaștere și **nu** decide identitatea — doar `imagine → vector`.

Recunoașterea rămâne pe telefon (Pontaj). Website-ul + API-ul principal stochează vectorul și îl trimit pe mobil prin `bootstrap` / `sync`.

---

## 1. Setări necesare pe Website / backend

Configurează aceste variabile de mediu (sau secrets în Lovable / hosting), **nu** în codul client public:

| Setare | Exemplu | Descriere |
|--------|---------|-----------|
| `EMBEDDING_SERVICE_URL` | `http://10.x.x.x:8080` sau `https://embed.internal.example.com` | URL de bază al serviciului (fără slash final) |
| `EMBEDDING_SERVICE_TOKEN` | secret lung, același ca pe server | Token shared secret pentru autentificare |

**Important:**

- Apelurile trebuie făcute **din backend-ul website-ului** (server-side), nu din browserul utilizatorului — altfel tokenul ar fi expus.
- Serviciul este **intern**: rețea privată Hetzner / firewall allowlist / reverse proxy. Nu-l expune public fără auth + TLS.
- La deploy pe Hetzner, `EMBEDDING_SERVICE_TOKEN` trebuie să fie **identic** cu `EMBEDDING_AUTH_TOKEN` din `.env`-ul serviciului de embedding.
- Timeout recomandat: **10–30 s** (CPU, ~sub 500 ms tipic, dar enrollment poate varia).

Mapare către modelul mobil (`FaceEmbeddingDto`):

| Câmp DB / API mobil | Sursă din răspunsul serviciului |
|---------------------|----------------------------------|
| `employeeId` | ID-ul angajatului din HR (trimis și ca `employeeId` în request) |
| `version` | `data.modelVersion` |
| `vector` | `data.vector` (192 float-uri, deja L2-normalizate) |

`recognitionThreshold` pe mobil **nu** vine din acest serviciu. Pentru MobileFaceNet începeți din date reale (~**0.22–0.28**), **nu** 0.85.

---

## 2. Apeluri către serviciu

### 2.1. Health check (opțional, fără auth)

Folosit la startup / monitoring.

```http
GET {EMBEDDING_SERVICE_URL}/health
```

Nu necesită token.

---

### 2.2. Generare embedding (obligatoriu la salvare poză)

Apelat când se creează sau se înlocuiește poza de enrollment a angajatului.

```http
POST {EMBEDDING_SERVICE_URL}/v1/embeddings
Authorization: Bearer {EMBEDDING_SERVICE_TOKEN}
Content-Type: multipart/form-data
```

Alternativ la header-ul Bearer, este acceptat și:

```http
X-Embedding-Token: {EMBEDDING_SERVICE_TOKEN}
```

#### Câmpuri `multipart/form-data`

| Câmp | Tip | Obligatoriu | Note |
|------|-----|-------------|------|
| `image` | fișier | da | JPEG sau PNG — poza de înscriere |
| `employeeId` | string | nu | Echo în răspuns; util pentru log / upsert |
| `detectFace` | bool | nu (default `true`) | `true` = detectează o singură față și crop; `false` = întreaga imagine e tratată ca crop de față |

**Recomandare v1 website:** `detectFace=true` (utilizatorul încarcă o poză frontală clară, o singură persoană).

#### Exemplu `curl`

```bash
curl -sS -X POST "$EMBEDDING_SERVICE_URL/v1/embeddings" \
  -H "Authorization: Bearer $EMBEDDING_SERVICE_TOKEN" \
  -F "image=@./poza-angajat.jpg" \
  -F "employeeId=uuid-angajat" \
  -F "detectFace=true"
```

#### Flux recomandat pe website

1. Utilizatorul încarcă / înlocuiește poza angajatului.
2. Backend-ul apelează `POST /v1/embeddings`.
3. **Succes:** salvează poza în storage + upsert embedding (`employeeId`, `version`, `vector`).
4. **Eroare față** (`NO_FACE`, `MULTIPLE_FACES`, `FACE_TOO_SMALL`): blochează salvarea ca „enrollment complet” sau marchează „înscriere incompletă” și afișează mesaj clar în UI.
5. **Eroare tehnică** (`UNAUTHORIZED`, `MODEL_UNAVAILABLE`, timeout): mesaj de tip „serviciu indisponibil”, retry / support — nu șterge embedding-ul vechi dacă exista deja unul valid.

La schimbarea modelului pe server (`modelVersion` incrementat): job de re-înscriere în batch pentru toți angajații cu poză.

---

## 3. Răspunsuri de la serviciu

### 3.1. `GET /health` — 200

```json
{
  "ok": true,
  "modelVersion": 1,
  "modelSha256": "8005cc62938e041dc2dc2e766e594ca3ce844fca4f4907bc996ad9177015a143",
  "embeddingDim": 192
}
```

| Câmp | Semnificație |
|------|----------------|
| `ok` | `true` dacă modelul TFLite e încărcat |
| `modelVersion` | Versiunea logică a embedding-ului (se incrementează la schimbarea modelului) |
| `modelSha256` | Hash-ul fișierului `mobilefacenet.tflite` |
| `embeddingDim` | Dimensiunea vectorului (**192**) |

Dacă `ok` este `false`, nu apela enrollment până la remediere.

---

### 3.2. `POST /v1/embeddings` — succes 200

```json
{
  "success": true,
  "data": {
    "employeeId": "uuid-angajat",
    "modelVersion": 1,
    "embeddingDim": 192,
    "vector": [0.012, -0.034, "... 192 float-uri ..."],
    "face": {
      "boundingBox": { "x": 120, "y": 80, "width": 200, "height": 240 },
      "detector": "mediapipe"
    }
  }
}
```

| Câmp | Semnificație |
|------|----------------|
| `success` | `true` |
| `data.employeeId` | Echo din request (sau `null`) |
| `data.modelVersion` | De salvat ca `version` în DB / sync mobil |
| `data.embeddingDim` | Trebuie să fie `192` |
| `data.vector` | Lista de 192 float, **L2-normalizată** — gata de trimis pe telefon |
| `data.face` | Prezent dacă `detectFace=true`; `null` dacă `detectFace=false` |
| `data.face.boundingBox` | Cutia de crop (după marginea de 25%), în pixeli pe imaginea orientată EXIF |
| `data.face.detector` | Momentan `"mediapipe"` |

**Nu** logați vectorul complet sau imaginea brută în logurile de producție.

---

### 3.3. Erori

Corp tipic:

```json
{
  "success": false,
  "code": "NO_FACE",
  "message": "No face detected",
  "detail": null
}
```

| HTTP | `code` | Când | Acțiune UI sugerată |
|------|--------|------|---------------------|
| 400 | `NO_FACE` | Nicio față detectată | Cere o poză frontală clară, o singură persoană |
| 400 | `MULTIPLE_FACES` | Mai multe fețe | Cere o poză doar cu angajatul |
| 400 | `INVALID_IMAGE` | Fișier corupt / format nesuportat | Reîncarcă JPEG/PNG valid |
| 401 | `UNAUTHORIZED` | Token lipsă sau greșit | Config / ops — nu e greșeala userului |
| 422 | `FACE_TOO_SMALL` | Fața e prea mică în cadru | Cere o poză mai apropiată |
| 503 | `MODEL_UNAVAILABLE` | Modelul TFLite nu e încărcat | Retry / alertă ops |

Mesajele din `message` sunt în engleză (serviciu); website-ul poate mapa `code` la texte românești în UI.

---

## 4. Checklist scurt pentru Lovable

- [ ] Secrets: `EMBEDDING_SERVICE_URL` + `EMBEDDING_SERVICE_TOKEN` (doar server-side)
- [ ] La create/update poză angajat → `POST /v1/embeddings` cu `detectFace=true`
- [ ] La succes → upsert `employeeId` + `version` (`modelVersion`) + `vector`
- [ ] La `NO_FACE` / `MULTIPLE_FACES` / `FACE_TOO_SMALL` → UX clar, fără embedding invalid
- [ ] Bootstrap/sync mobil servește embeddings pentru angajații înscriși
- [ ] Nu expune tokenul în frontend; nu loga imaginile / vectorii compleți

---

## 5. Referințe

- Contract detaliat: `PLAN.md` din repo-ul `AsphaltOS-face-embedding-service`
- Preprocesare / crop: `PREPROCESS.md`
- Verificare parity Android (cosine ~0.99 pe fixture real): `VERIFY.md`
- OpenAPI local: `{EMBEDDING_SERVICE_URL}/docs` când serviciul rulează
