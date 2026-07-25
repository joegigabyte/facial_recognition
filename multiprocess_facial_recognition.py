import face_recognition
import os
from shutil import copyfile
import concurrent.futures
import time
from pathlib import Path
import glob

# multiprocessing Execution time in seconds:  16.116139888763428
# single core processing Execution time in seconds:  52.571857929229736

################## define all functions first ##################

def encode_known(picture):
    loaded_photo = face_recognition.load_image_file(picture)
    return face_recognition.face_encodings(loaded_photo)[0]

def encode_unknown(picture):
    loaded_photo = face_recognition.load_image_file(picture)
    return face_recognition.face_encodings(loaded_photo)[:]

def compare_faces(list_known, unknown_encoded_pic):
    for indv_face in unknown_encoded_pic:
        results = face_recognition.compare_faces(list_known, indv_face)
        if True in results:
            return True
        else:
            return False

def copy_pic(source_dir, destination_dir, picture_file):
    # directories need to be in RAW strings
    copyfile(f'{source_dir}/{picture_file}', f'{destination_dir}/{picture_file}')

def clean_directory(directory_list):
    final_directory = directory_list
    if '.DS_Store' in final_directory:
        final_directory.remove('.DS_Store')
    if '.localized' in final_directory:
        final_directory.remove('.localized')
    return final_directory



################################################################

cwd = os.getcwd()
encoding_directory = Path(cwd, "encode_folder")
# os.chdir(encoding_directory)
print(os.listdir())


#     # encode known faces and store it as a variable '
# encode_pictures = glob.glob("./*.png")

# joey_encode = encode_known('joey_encode.jpg')
# lauren_encode = encode_known('lauren_encode.jpg')
# marsel_encode = encode_known('marsel_encode.jpg')
# nimesh_encode = encode_known('nimesh_encode.jpg')
# diego_encode = encode_known('diego_encode.jpg')
# virgil_encode = encode_known('virgil_encode.jpg')

# known_encoded_list = [joey_encode, lauren_encode, marsel_encode, nimesh_encode, diego_encode, virgil_encode]

# ################## loop through unknown pics and each unknown faces ##################

# change to glob list 
# unknown_directory = r'/Users/joeywong/Library/CloudStorage/GoogleDrive-joeywong.861@gmail.com/My Drive/jowo5025@colorado.edu Drive/Whole G Drive/Jinbei default docs/Python projects/Facial Recognition/unknown_folder'
# # destination_directory = r'/Users/joeywong/Library/CloudStorage/GoogleDrive-joeywong.861@gmail.com/My Drive/jowo5025@colorado.edu Drive/Whole G Drive/Jinbei default docs/Python projects/Facial Recognition/contains_known_faces'
    

# os.chdir(unknown_directory)

# unknown_pic_list = os.listdir(unknown_directory)
# unknown_pic_list = clean_directory(unknown_pic_list)
# # print(unknown_pic_list)

# def encode_copy_combo(pic):
#     unknown_directory = r'/Users/joeywong/Library/CloudStorage/GoogleDrive-joeywong.861@gmail.com/My Drive/jowo5025@colorado.edu Drive/Whole G Drive/Jinbei default docs/Python projects/Facial Recognition/unknown_folder'
#     destination_directory = r'/Users/joeywong/Library/CloudStorage/GoogleDrive-joeywong.861@gmail.com/My Drive/jowo5025@colorado.edu Drive/Whole G Drive/Jinbei default docs/Python projects/Facial Recognition/contains_known_faces'
#     unknown_encoded = encode_unknown(pic)
#     compare_result = compare_faces(known_encoded_list, unknown_encoded)
#     if compare_result == True:
#         return copy_pic(unknown_directory, destination_directory, pic)



# def main():
#     startTime = time.time()
    
#     with concurrent.futures.ProcessPoolExecutor() as executor:
#             executor.map(encode_copy_combo, unknown_pic_list)
    
#     executionTime = (time.time() - startTime)
#     print('Execution time in seconds:  ' + str(executionTime))

# if __name__ == '__main__':
#     main() 