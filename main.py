import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as img
import os
from dotenv import load_dotenv
from skimage.color import rgb2gray
from skimage.transform import resize

from save_utils import (
    save_mean_face,
    save_eigenfaces,
    save_approximate_image,
    save_images_classification,
    save_person_recognition,
)

# Carregando variáveis de ambiente
load_dotenv()

img_size = (240, 160)
list_vector_images = []

# Caminhos carregados do arquivo .env
database_path = os.getenv("DATABASE_PATH")
image_approximation1_path = os.getenv("IMAGE_APPROXIMATION_PATH")
image_recognition1_path = os.getenv("IMAGE_RECOGNITION_PATH")
person1_folder_path = os.getenv("PERSON1_FOLDER_PATH")
person2_folder_path = os.getenv("PERSON2_FOLDER_PATH")


def build_image_matrix(folder):
    images = []

    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        image = img.imread(img_path)

        # Convertendo as imagens para escala de cinza
        if image.ndim == 3:
            image = rgb2gray(image)

        # Convertendo as imagens para vetores
        vector_image = image.flatten()

        # Adicionando as imagens ao array
        images.append(vector_image)
        list_vector_images.append(vector_image)

    # Matriz onde cada coluna é uma das imagens
    images_matrix = np.array(images).T
    return images_matrix


def build_eigenfaces_matrix(folder, use_mean_face=True):
    images_matrix = build_image_matrix(folder)
    mean_face = np.zeros(images_matrix.shape[0])

    # Calculando o vetor médio
    for i in range(images_matrix.shape[1]):
        mean_face += images_matrix[:, i]
    mean_face /= images_matrix.shape[1]

    if use_mean_face:
        # Subtraindo o vetor médio de cada imagem
        images_matrix = images_matrix - mean_face[:, np.newaxis]

    simple_covariance_matrix = np.matmul(images_matrix.T, images_matrix)
    # Autovalores e autovetores da matriz mais simples (os autovetores são as colunas de uma matriz)
    eigenvalues, eigenvectors = np.linalg.eig(simple_covariance_matrix)

    eigen_pairs = [
        (eigenvalues[i], eigenvectors[:, i]) for i in range(len(eigenvalues))
    ]
    # Ordenando os pares de autovetores e autovalores em ordem decrescente em relação aos autovalores
    eigen_pairs.sort(key=lambda x: x[0], reverse=True)

    # Número de eigenfaces principais a serem usadas
    num_eigenfaces = len(eigen_pairs)

    # Matriz onde cada coluna é um autovetor da matriz de covariância simplificada
    eigenvectors_matrix = np.array([pair[1] for pair in eigen_pairs[:num_eigenfaces]]).T

    # Matriz onde cada coluna é um autovetor da matriz de covariância original
    eigenfaces_matrix = np.matmul(images_matrix, eigenvectors_matrix)

    # Normalizando os autovetores
    for i in range(eigenfaces_matrix.shape[1]):
        coluna = eigenfaces_matrix[:, i]
        eigenfaces_matrix[:, i] /= np.linalg.norm(coluna)

    return eigenfaces_matrix, mean_face


def show_mean_face(mean_face):
    """Exibe a face média na tela."""
    # Reconstruindo a imagem a partir do vetor médio
    reconstructed_image = mean_face.reshape(img_size)

    # Exibindo a imagem
    plt.imshow(reconstructed_image, cmap="gray")
    plt.axis("off")
    plt.show()


def show_eigenfaces(eigenfaces_matrix):
    """Exibe as primeiras 15 eigenfaces na tela."""
    # Mostrando as primeiras 15 eigenfaces
    limit = min(15, eigenfaces_matrix.shape[1])
    eigenfaces = []

    for i in range(limit):
        eigenvector = eigenfaces_matrix[:, i]

        # Reconstruindo a imagem a partir do autovetor obtido
        eigenface = eigenvector.reshape(img_size)
        eigenfaces.append(eigenface)

    num_eigenfaces = len(eigenfaces)
    fig, axes = plt.subplots(3, 5, figsize=(21, 15))

    for i, ax in enumerate(axes.flat):
        if i < num_eigenfaces:
            ax.imshow(eigenfaces[i], cmap="gray")
            ax.set_title(f"Eigenface {i+1}")
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.show()


def _process_approximate_image(path_image, eigenfaces_matrix, mean_face):
    """Processa a aproximação de uma imagem usando eigenfaces."""
    new_image = img.imread(path_image)

    # Convertendo a imagem para escala de cinza
    if new_image.ndim == 3:
        new_image = rgb2gray(new_image)

    # Redimensionando a imagem
    new_image = resize(new_image, img_size, anti_aliasing=True)

    # Subtraindo o vetor médio
    new_image_vector = new_image.flatten() - mean_face

    # Quantidade de eigenfaces a serem testadas
    num_eigenfaces = [1, 10, 50, 100, 500, 1000, 1750, 2500]
    num_eigenfaces.append(eigenfaces_matrix.shape[1])

    reconstructed_images = []

    for num_eigenface in num_eigenfaces:
        work_matrix = eigenfaces_matrix[:, :num_eigenface]

        # Vetor com os tamanhos das projeções da imagem no subespaço gerado pelos autovetores
        weights = np.matmul(work_matrix.T, new_image_vector)

        # Reconstruindo a imagem
        reconstructed_image_vector = np.matmul(work_matrix, weights)
        reconstructed_image_vector = mean_face + reconstructed_image_vector
        reconstructed_image = reconstructed_image_vector.reshape(img_size)
        reconstructed_images.append(reconstructed_image)

    return new_image, reconstructed_images, num_eigenfaces


def show_approximate_image(path_image, eigenfaces_matrix, mean_face):
    """Exibe a aproximação de uma imagem na tela."""
    new_image, reconstructed_images, num_eigenfaces = _process_approximate_image(
        path_image, eigenfaces_matrix, mean_face
    )

    # Layout: 2 grandes no topo, 8 menores embaixo (2 linhas de 4)
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.15, wspace=0.15)

    # Imagem original (topo esquerdo - ocupa 2 colunas)
    ax_original = fig.add_subplot(gs[0, :2])
    ax_original.imshow(new_image, cmap="gray")
    ax_original.set_title("imagem original", fontsize=12)
    ax_original.axis("off")

    # Última aproximação (topo direito - ocupa 2 colunas)
    ax_final = fig.add_subplot(gs[0, 2:])
    ax_final.imshow(reconstructed_images[-1], cmap="gray")
    ax_final.set_title(f"{num_eigenfaces[-1]} eigenfaces", fontsize=12)
    ax_final.axis("off")

    # 8 aproximações intermediárias (2 linhas de 4)
    for i in range(8):
        row = 1 + (i // 4)
        col = i % 4
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(reconstructed_images[i], cmap="gray")
        ax.set_title(f"{num_eigenfaces[i]} eigenfaces", fontsize=10)
        ax.axis("off")

    plt.show()


def _process_images_classification(
    path_person1, path_person2, eigenfaces_matrix, mean_face
):
    """Processa a classificação de imagens de duas pessoas."""
    # Projetando no plano formado pelas eigenfaces 5 e 6
    work_matrix = eigenfaces_matrix[:, [4, 5]]

    person1 = []
    person2 = []

    # Processando as imagens da pessoa 1
    for filename in os.listdir(path_person1):
        img_path = os.path.join(path_person1, filename)
        image = img.imread(img_path)

        # Convertendo a imagem para escala de cinza
        if image.ndim == 3:
            image = rgb2gray(image)

        # Redimensionando a imagem
        image = resize(image, img_size, anti_aliasing=True)

        # Subtraindo o vetor médio
        image_vector = image.flatten() - mean_face

        # Calculando os pesos
        weights_image = np.matmul(work_matrix.T, image_vector)
        person1.append(weights_image)

    # Processando as imagens da pessoa 2
    for filename in os.listdir(path_person2):
        img_path = os.path.join(path_person2, filename)
        image = img.imread(img_path)

        # Convertendo a imagem para escala de cinza
        if image.ndim == 3:
            image = rgb2gray(image)

        # Redimensionando a imagem
        image = resize(image, img_size, anti_aliasing=True)

        # Subtraindo o vetor médio
        image_vector = image.flatten() - mean_face

        # Calculando os pesos
        weights_image = np.matmul(work_matrix.T, image_vector)
        person2.append(weights_image)

    # Extraindo as coordenadas x e y dos vetores
    x1, y1 = zip(*person1)
    x2, y2 = zip(*person2)

    return x1, y1, x2, y2


def show_images_classification(
    path_person1, path_person2, eigenfaces_matrix, mean_face
):
    """Exibe o gráfico de classificação de imagens na tela."""
    x1, y1, x2, y2 = _process_images_classification(
        path_person1, path_person2, eigenfaces_matrix, mean_face
    )

    # Plotando o gráfico
    plt.figure(figsize=(10, 8))
    plt.scatter(x1, y1, color="blue", marker="o", label="Pessoa 1")
    plt.scatter(x2, y2, color="red", marker="x", label="Pessoa 2")
    plt.title("Gráfico dos Pontos Representados por Duas Pessoas")
    plt.xlabel("Eigenface 5")
    plt.ylabel("Eigenface 6")
    plt.grid(True)
    plt.axhline(0, color="black", linewidth=0.5)
    plt.axvline(0, color="black", linewidth=0.5)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend()
    plt.show()


def _process_person_recognition(
    path_image, eigenfaces_matrix, mean_face, num_eigenfaces
):
    """Processa o reconhecimento de uma pessoa."""
    image = img.imread(path_image)

    # Convertendo a imagem para escala de cinza
    if image.ndim == 3:
        image = rgb2gray(image)

    # Redimensionando a imagem
    image = resize(image, img_size, anti_aliasing=True)

    # Subtraindo o vetor médio
    image_vector = image.flatten() - mean_face

    # Quanto maior o número de eigenfaces, mais preciso e demorado será
    work_matrix = eigenfaces_matrix[:, :num_eigenfaces]

    weights = np.matmul(work_matrix.T, image_vector)
    best_vector_image = list_vector_images[0]
    min_distance = 0

    # Encontrando a imagem mais próxima
    for index, vec_image in enumerate(list_vector_images):
        vec_image_manipulated = vec_image - mean_face
        weights_compare = np.matmul(work_matrix.T, vec_image_manipulated)

        # Calculando a distância Euclidiana
        euclidian_distance = np.linalg.norm(weights - weights_compare)

        if index == 0:
            best_vector_image = vec_image
            min_distance = euclidian_distance
        else:
            if euclidian_distance < min_distance:
                best_vector_image = vec_image
                min_distance = euclidian_distance

    best_image = best_vector_image.reshape(img_size)
    return image, best_image


def show_person_recognition(path_image, eigenfaces_matrix, mean_face, num_eigenfaces):
    """Exibe o reconhecimento facial na tela."""
    image, best_image = _process_person_recognition(
        path_image, eigenfaces_matrix, mean_face, num_eigenfaces
    )

    # Exibindo a imagem original e a melhor aproximação
    fig, axes = plt.subplots(1, 2, figsize=(10, 7))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Pessoa")
    axes[0].axis("off")

    axes[1].imshow(best_image, cmap="gray")
    axes[1].set_title("Melhor aproximação")
    axes[1].axis("off")

    plt.show()


def clear_screen():
    """Limpa a tela do terminal."""
    os.system("cls" if os.name == "nt" else "clear")


def print_menu():
    """Exibe o menu principal."""
    print("\n" + "=" * 50)
    print("       EIGENFACES - MENU PRINCIPAL")
    print("=" * 50)
    print("\n[1] Exibir face média")
    print("[2] Salvar face média")
    print("[3] Exibir eigenfaces")
    print("[4] Salvar eigenfaces")
    print("[5] Exibir aproximação de imagem")
    print("[6] Salvar aproximação de imagem")
    print("[7] Exibir classificação de imagens")
    print("[8] Salvar classificação de imagens")
    print("[9] Exibir reconhecimento facial")
    print("[10] Salvar reconhecimento facial")
    print("[0] Sair")
    print("=" * 50)


def get_user_choice():
    """Obtém a escolha do usuário."""
    try:
        choice = input("\nDigite sua opção: ").strip()
        return int(choice)
    except ValueError:
        return -1


def main():
    """Função principal com menu interativo."""
    print("\n" + "=" * 50)
    print("       EIGENFACES - SISTEMA DE RECONHECIMENTO")
    print("=" * 50)
    print("\nCarregando dados e calculando eigenfaces...")
    print("Isso pode levar alguns segundos...\n")

    # Montando a matriz de autofaces
    eigenfaces_matrix, mean_face = build_eigenfaces_matrix(database_path)

    print("Dados carregados com sucesso!")
    print(f"Total de eigenfaces: {eigenfaces_matrix.shape[1]}")

    while True:
        print_menu()
        choice = get_user_choice()

        if choice == 0:
            print("\nEncerrando o programa. Até logo!")
            break

        elif choice == 1:
            print("\nExibindo face média...")
            show_mean_face(mean_face)

        elif choice == 2:
            print("\nSalvando face média...")
            save_mean_face(mean_face, img_size)

        elif choice == 3:
            print("\nExibindo eigenfaces...")
            show_eigenfaces(eigenfaces_matrix)

        elif choice == 4:
            print("\nSalvando eigenfaces...")
            save_eigenfaces(eigenfaces_matrix, img_size)

        elif choice == 5:
            print(f"\nExibindo aproximação de: {image_approximation1_path}")
            show_approximate_image(
                image_approximation1_path, eigenfaces_matrix, mean_face
            )

        elif choice == 6:
            print(f"\nSalvando aproximação de: {image_approximation1_path}")
            new_image, reconstructed_images, num_eigenfaces = (
                _process_approximate_image(
                    image_approximation1_path, eigenfaces_matrix, mean_face
                )
            )
            save_approximate_image(new_image, reconstructed_images, num_eigenfaces)

        elif choice == 7:
            print("\nExibindo classificação de imagens...")
            show_images_classification(
                person1_folder_path, person2_folder_path, eigenfaces_matrix, mean_face
            )

        elif choice == 8:
            print("\nSalvando classificação de imagens...")
            x1, y1, x2, y2 = _process_images_classification(
                person1_folder_path, person2_folder_path, eigenfaces_matrix, mean_face
            )
            save_images_classification(x1, y1, x2, y2)

        elif choice == 9:
            num_eigenfaces_input = input(
                "Digite o número de eigenfaces a usar (padrão: 500): "
            ).strip()
            num_ef = int(num_eigenfaces_input) if num_eigenfaces_input else 500
            print(f"\nExibindo reconhecimento facial com {num_ef} eigenfaces...")
            show_person_recognition(
                image_recognition1_path, eigenfaces_matrix, mean_face, num_ef
            )

        elif choice == 10:
            num_eigenfaces_input = input(
                "Digite o número de eigenfaces a usar (padrão: 500): "
            ).strip()
            num_ef = int(num_eigenfaces_input) if num_eigenfaces_input else 500
            print(f"\nSalvando reconhecimento facial com {num_ef} eigenfaces...")
            image, best_image = _process_person_recognition(
                image_recognition1_path, eigenfaces_matrix, mean_face, num_ef
            )
            save_person_recognition(image, best_image)

        else:
            print("\nOpção inválida! Por favor, escolha uma opção válida.")

        input("\nPressione Enter para continuar...")


if __name__ == "__main__":
    main()
