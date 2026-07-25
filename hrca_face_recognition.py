import face_recognition

marsel_photo = face_recognition.load_image_file('marsel_encode.jpg')
joey_photo = face_recognition.load_image_file('joey_encode.jpg')
lauren_photo = face_recognition.load_image_file('lauren_encode.jpg')
# face_locations = face_recognition.face_locations(marsel_photo)

# print(face_locations)

marsel_face_encoding = face_recognition.face_encodings(marsel_photo)[0]
joey_face_encoding = face_recognition.face_encodings(joey_photo)[0]
lauren_face_encoding = face_recognition.face_encodings(lauren_photo)[0]
# outputs an arrap, to refer to the list inside the array, [0] allows us to do that
# print(marsel_face_encoding)

unknown_photo = face_recognition.load_image_file('JW104504.jpg')
# unknown_face_location = face_recognition.face_locations(unknown_photo)
unknown_photo_encoding = face_recognition.face_encodings(unknown_photo)[:]


print(unknown_photo_encoding)

for indv_face in unknown_photo_encoding:
    # print(indv_face)
    results = face_recognition.compare_faces([lauren_face_encoding, joey_face_encoding, marsel_face_encoding], indv_face)
    print(results)
    if True in results:
        print('match has been found')

# results = face_recognition.compare_faces([marsel_face_encoding], unknown_photo_encoding)

# print(results)