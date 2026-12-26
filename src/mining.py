
import torch


def mine_triplets(embeddings, labels, strategy="semi-hard",
                  margin=0.2):

    if strategy not in ["easy", "hard", "semi-hard"]:
        raise ValueError("Unknown mining strategy")

    distances = torch.cdist(embeddings, embeddings, p=2)

    anchors = []
    positives = []
    negatives = []

    for i in range(len(labels)):

        positive_mask = (
            (labels == labels[i]) &
            (torch.arange(len(labels), device=labels.device) != i)
        )

        negative_mask = labels != labels[i]

        positive_indices = torch.where(positive_mask)[0]
        negative_indices = torch.where(negative_mask)[0]

        if len(positive_indices) == 0 or len(negative_indices) == 0:
            continue

        positive_distances = distances[i, positive_indices]
        negative_distances = distances[i, negative_indices]

        if strategy == "hard":

            p_idx = positive_indices[
                torch.argmax(positive_distances)
            ]

            n_idx = negative_indices[
                torch.argmin(negative_distances)
            ]

        elif strategy == "easy":

            p_idx = positive_indices[
                torch.argmin(positive_distances)
            ]

            n_idx = negative_indices[
                torch.argmax(negative_distances)
            ]

        else:

            # Hardest positive
            p_position = torch.argmax(positive_distances)
            p_idx = positive_indices[p_position]

            d_ap = positive_distances[p_position]

            # Semi-hard negative:
            # d_ap < d_an < d_ap + margin
            semi_mask = (
                (negative_distances > d_ap) &
                (negative_distances < d_ap + margin)
            )

            candidates = torch.where(semi_mask)[0]

            if len(candidates) > 0:

                candidate_distances = negative_distances[candidates]

                selected = torch.argmin(candidate_distances)

                n_idx = negative_indices[candidates[selected]]

            else:

                # Fallback to nearest negative
                # farther than the positive
                valid = torch.where(negative_distances > d_ap)[0]

                if len(valid) > 0:
                    selected = valid[
                        torch.argmin(negative_distances[valid])
                    ]
                    n_idx = negative_indices[selected]
                else:
                    n_idx = negative_indices[
                        torch.argmin(negative_distances)
                    ]

        anchors.append(i)
        positives.append(int(p_idx))
        negatives.append(int(n_idx))

    if not anchors:
        empty = torch.empty(
            0, dtype=torch.long, device=labels.device
        )
        return empty, empty, empty

    return (
        torch.tensor(anchors, device=labels.device),
        torch.tensor(positives, device=labels.device),
        torch.tensor(negatives, device=labels.device)
    )
