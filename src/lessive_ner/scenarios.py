"""Scénarios et fragments rédigés pour les lots synthétiques du ticket 05."""

TRAIN = {
    "fr": {
        "mail": (
            (
                "Objet : rapp. de prêt\r\nBonjour {person}, le service de {org} confirme le retour du lot de maquettes.",
                "📦 Le carton remis par {person} contient les fiches de {org}. Le bordereau est à part, svp.",
                "Rép. à la demande du matin : {person} peut passer par {place} pour prendre le dossier.\r\nMerci.",
                "Le dossier de presse de {org} est prêt. {person} vient le chercher chez nous.\r\nSignature : {other}",
            ),
            (
                "Pensez à désactiver l’accusé de réception avant l’envoi collectif.",
                "Le module {product} a mis le message en attente faute de pièce jointe.",
            ),
            (
                "La caisse de papier repart avec la navette.",
                "L’adresse générique suffit pour le suivi.",
                "Le lot voyage à plat dans un emballage gris.",
                "Un intercalaire marque la page à reproduire.",
                "Prière de garder le ruban autour du colis.",
            ),
        ),
        "hr-school": (
            (
                "Fiche d’accueil. Responsable du vestiaire : {person}. Organisation de rattachement : {org}.",
                "La salle de travail de {person} change pendant l’atelier ; {other} gère les inscriptions.",
                "Au relevé des objets trouvés, {person} a déclaré un livre. Le casier est ouvert à {place}.",
                "L’atelier est animé par {person}. Le suivi de {person} se fait sur une feuille distincte.",
            ),
            (
                "La consigne d’évacuation affichée concerne les locaux prêtés pendant les cours.",
                "Le professeur remplaçant note les prêts sans inscrire les absences.",
            ),
            (
                "Répartir le matériel par tables de cinq.",
                "Le panier du bas est pour les crayons à tailler.",
                "Les fiches de couleur restent dans le vestiaire.",
                "Les casiers de passage se ferment au loquet.",
                "Le trousseau partagé circule entre les deux ateliers.",
            ),
        ),
        "admin-insurance": (
            (
                "Le numéro de contrôle de {org} figure sous le paraphe de {person}.",
                "Dans le relevé de prêt, {person} confirme l’état du vélo. Le retrait se fait à {place}.",
                "{person} a demandé de corriger la surface assurée. {other} signe la page de remplacement.",
                "Le bordereau de {org} désigne {person} comme mandataire ; une procuration doit être jointe.",
            ),
            (
                "Le relevé reçu comporte une agrafe sur la page qui doit être photocopiée.",
                "Le centre de gestion demande de vérifier le numéro imprimé dans la marge.",
            ),
            (
                "Aucun original ne doit être agrafé à la décharge.",
                "La mesure en mètres figure dans l’annexe.",
                "Le tampon traverse le feuillet mince.",
                "Le justificatif laisse vide la dernière case.",
                "Les pochettes déchirées seront remplacées à l’accueil.",
            ),
        ),
        "it": (
            (
                "Cmd : clavier de rechange remis à {person} pour le poste de prêt de {org}.",
                "Incident de la borne tactile. Escalade à {person} si {other} ne confirme pas le retour d’image.",
                "Le certificat déposé par {person} a été renouvelé. Le poste secondaire reste à {place}.",
                "Le compte de {person} a été rétabli. Pour la permanence, joindre {other}.",
            ),
            (
                "Rotation du compte imprimante invité terminée, sans changement de profil local.",
                "Le paquet {product} écrit son avertissement dans la console de maintenance.",
            ),
            (
                "Le numéro de port est inscrit sur l’étiquette bleue.",
                "Le périphérique reste branché sur le banc de test.",
                "La prise de gauche ne fournit pas d’alimentation.",
                "Le point d’accès n’accepte que le réseau de service.",
                "L’adaptateur de secours est dans le tiroir haut.",
            ),
        ),
        "minutes": (
            (
                "{person} présente le plan de la rive du {river}. Le groupe ajourne la visite.",
                "Proposition de {person} pour le rangement : la commission de {org} doit rendre un avis.",
                "La séance déléguée à {person} sera tenue à {place}, avec une table pour les pièces originales.",
                "{person} fait observer que le devis est incomplet. {other} demande de joindre les plans.",
            ),
            (
                "La commission réserve la salle {room} pour les interventions du matin.",
                "La séance adopte le dernier point par assentiment, après réouverture des échanges.",
            ),
            (
                "Le micro resté muet sera remplacé.",
                "Le rapporteur ouvre un dossier de suivi papier.",
                "Les observations suivent l’ordre des feuillets.",
                "La note sur les travaux reste sous enveloppe.",
                "Le public peut consulter les plans sur place.",
            ),
        ),
    },
    "en": {
        "mail": (
            (
                "📬 A bundle from {org} arrived with a note for {person}. Could you route it to the correct pigeonhole?",
                "Re: labels for the open day. Let {person} know that the spares are with {other}.",
                "The collection address is {place}. A separate envelope marked for {person} goes with the van.",
                "Short reply requested.\r\nPlease confirm to {person} that {org} can send the originals together.",
            ),
            (
                "Do not reply all when asking for a second copy of the receipt.",
                "A draft saved in {product} has been flagged for a missing delivery note.",
            ),
            (
                "The paper bundle is tied with green string.",
                "Outside deliveries go to the shelf under the stairs.",
                "The courier will take two sealed boxes.",
                "The blank labels can go in the mail tray.",
                "One copy is for the noticeboard by the entrance.",
            ),
        ),
        "hr-school": (
            (
                "{person} can check the costume rail before the rehearsal led by {other}.",
                "The register lists {person} as the escort for the equipment borrowed from {org}.",
                "Place {person} at the visitor desk during the workshop in {place}.",
                "The assessment will be handed to {person}. A duplicate for {person} stays in the archive.",
            ),
            (
                "Only the cleaning roster needs to be updated once the rehearsal ends.",
                "Blank lanyards are available to visitors who arrive after roll call.",
            ),
            (
                "No one needs to carry the folded tables upstairs.",
                "Put the damp coats beside the heater.",
                "The spare sheet has room for only eight signatures.",
                "The tray of badges stays on the lower shelf.",
                "The hall remains accessible from the side yard.",
            ),
        ),
        "admin-insurance": (
            (
                "The release form from {org} shows {person} as the person who collected the tools.",
                "On the transfer record, {person} lists {place} as the point where custody changes.",
                "{person} has supplied a photograph of the serial plate. {other} will sign the inventory page.",
                "Make the amendment in the file belonging to {person} and notify the desk at {org}.",
            ),
            (
                "The attached inventory covers only equipment carried by hand.",
                "A replacement receipt will be needed if the original has unreadable figures.",
            ),
            (
                "The foil wrapper must stay with the sample.",
                "A photocopy is accepted for the preliminary check.",
                "The pencil mark refers to the later inspection.",
                "Keep both slips in the smaller pocket.",
                "The form has a second box for unusual items.",
            ),
        ),
        "it": (
            (
                "Service desk note. {person} got a blank screen on the terminal operated by {org}.",
                "Register the donated monitor in {place}; let {person} know which socket is free.",
                "Access approved for {person}. {other} can rotate the temporary passcode later.",
                "The handheld unit reported a checksum error while {person} was helping {other}.",
            ),
            (
                "The broken scanner was removed, but the queue still shows its old port.",
                "The {product} plug-in exits after the input buffer fills up.",
            ),
            (
                "Do not remove the spare fan from the cabinet.",
                "The reader can operate without a network connection.",
                "The test station uses a separate power strip.",
                "An extension lead is taped to the back of the desk.",
                "The monitor settings can be restored by hand.",
            ),
        ),
        "minutes": (
            (
                "{person} circulated a sketch of the bridge over the {river}.",
                "{person} moved to accept the estimate from {org} before hearing the other bids.",
                "The committee asked {person} to visit the temporary shelter in {place}.",
                "After a question from {person}, {other} proposed moving the demonstration to the courtyard.",
            ),
            (
                "The speaker check takes place in the {room} room at noon.",
                "Members agreed to leave the last item in the papers for the next gathering.",
            ),
            (
                "Visitors were asked to wait on the landing.",
                "The spare projector was put back in its case.",
                "Three printed copies were left with the secretary.",
                "The doors on the south side stayed closed.",
                "The empty chair was removed before the demonstration.",
            ),
        ),
    },
}

VALIDATION = {
    "fr": {
        "mail": (
            (
                "Pour le déménagement du studio, prévenir {person} du gabarit de l’ascenseur.",
                "📥 Nouveau message\r\n{person} écrit à propos des sachets scellés dans le véhicule de {org}.",
                "{other} a rédigé le billet d’instructions ; le jeu d’étiquettes est chez {person}.",
                "Le centre de tri de {place} ne reçoit plus après dix-sept heures. Merci de le signaler à {person}.",
            ),
            (
                "Envoyer l’invitation au format portrait, avec la page de contact tournée vers le dessus.",
                "L’extension {product} sauvegarde l’objet du courriel dans un volet discret.",
            ),
            (
                "La boîte en liège est fragile.",
                "Faire glisser le bulletin à côté de la serrure.",
                "Les marque-pages sont emballés par douzaine.",
                "La livraison passe par la cour pavée.",
                "Une liasse de buvards protège la plaquette.",
            ),
        ),
        "hr-school": (
            (
                "Pour le prochain exercice, {person} et {other} échangent leurs pupitres.",
                "Dans le trombinoscope du stage, la vignette de {person} dépend de {org}.",
                "{person} apporte les chaussons dans le bâtiment relais de {place}.",
                "Entretien de mi-stage : {person} décrit son exercice. {other} prend des notes sur la tablette.",
            ),
            (
                "Le responsable de la salle vérifie que les élèves disposent d’une protection pour leur tablier.",
                "Le tableau de prêt distingue les outils pour droitiers et les outils pour gauchers.",
            ),
            (
                "Une bande de papier délimite la zone sèche.",
                "Les portes coulissantes restent ouvertes.",
                "Des gants sont disponibles près de l’évier.",
                "La réserve comporte un seul escabeau stable.",
                "Les feutres épais sèchent sur le rebord.",
            ),
        ),
        "admin-insurance": (
            (
                "Le constat de {person} décrit la chute d’un panneau fixé au bâtiment de {org}.",
                "Le justificatif de dépôt à {place} peut être retiré par {person} sur présentation du ticket.",
                "Dans la demande de dérogation, {person} donne pouvoir à {other} pour le retrait de la copie.",
                "L’instruction du recours signé par {person} incombe à {org} après paiement des frais.",
            ),
            (
                "Prière de ne pas photographier la feuille avec un reflet qui masque les petits caractères.",
                "Les objets signalés en dehors du périmètre figurent au bas du constat.",
            ),
            (
                "La page verte est destinée à la personne qui a déposé la pièce.",
                "Noter la profondeur au millimètre si la règle convient.",
                "Le fragment prélevé reste dans un tube transparent.",
                "Vérifier la cote au dos avant d’insérer le feuillet.",
                "Les bords du papier sont protégés par une chemise.",
            ),
        ),
        "it": (
            (
                "Après le remplacement de la sonde, {person} attend de {other} un relevé de température.",
                "Inv. matériel : la station prêtée par {org} est utilisée par\u00a0{person} depuis le dernier contrôle.",
                "Le clavier virtuel manque sur la borne de {place}. Faire un essai avec {person} avant toute réinstallation.",
                "{person} a signalé un bruit en veille et {other} a testé le boîtier sans batterie.",
            ),
            (
                "Le bouton d’arrêt du pupitre doit être maintenu enfoncé tant que le voyant clignote.",
                "La visionneuse {product} bloque l’aperçu quand le zoom est trop élevé.",
            ),
            (
                "Le câble aplati est à écarter.",
                "Le compteur mural a gardé son réglage.",
                "Brancher la sonde sur la borne d’essai mobile.",
                "L’indicateur de charge n’est visible que de biais.",
                "Le boîtier fendu reste en quarantaine.",
            ),
        ),
        "minutes": (
            (
                "{person} relève une différence de débit entre le {river} et le canal du moulin.",
                "À la demande de {person}, examiner l’isolant proposé par {org} pour l’abri.",
                "Le bureau estime que {person} pourra faire une démonstration publique à {place}.",
                "{person} souhaite intervertir les présentations, sous réserve d’un accord de {other}.",
            ),
            (
                "La salle {room} est occupée par la régie pendant toute la démonstration.",
                "Dans le relevé des échanges, rétablir les notes de séance dans leur ordre d’origine.",
            ),
            (
                "Recouvrir la table avant d’apporter les échantillons.",
                "Les panneaux d’information sont rangés à plat.",
                "La rampe doit rester libre pour le passage des caisses.",
                "Le support de l’affiche bloque la première marche.",
                "Les délégués n’ont pas utilisé la cloison mobile.",
            ),
        ),
    },
    "en": {
        "mail": (
            (
                "A tray of proofs for {person} is waiting at the gatehouse in {place}.",
                "Archive request\r\nThe orange docket from {org} belongs to {person}. Please keep the folded insert with it.",
                "{other} traced the missing envelope to the shelf used by {person}.",
                "Write to {person} about the framed prints delivered to the temporary offices of {org}.",
            ),
            (
                "Use the carbon copy with two punch holes on the left.",
                "The delivery note printed by {product} omits the paper size for the envelope.",
            ),
            (
                "The packet is held together with a paper clip.",
                "The skylight over the worktable is open.",
                "The wax seal must remain on the inner flap.",
                "There is a roll of parcel tape beside the door.",
                "A third envelope carries the prepaid stamp.",
            ),
        ),
        "hr-school": (
            (
                "For the knot-tying exercise, {person} demonstrates the first knot and {other} handles the spare cord.",
                "The induction sheet from {org} lists {person} as the mentor for the metalwork bench.",
                "{person} borrowed shears from the craft station in {place} for the practical class.",
                "{other} handed back the safety apron that {person} had hung in the temporary locker.",
            ),
            (
                "The stencil with the narrow letters is for the group that has finished tracing.",
                "The trainee on duty should turn over any cards that are still clipped to the board.",
            ),
            (
                "Narrow tables leave more space beside the radiator.",
                "The paper strips are sorted by thickness.",
                "No stencil should go into the water tray.",
                "The curtain has not fully dried yet.",
                "Leave the wax blocks in the bottom drawer.",
            ),
        ),
        "admin-insurance": (
            (
                "{person} initialled the map of the temporary access lane used by {org}.",
                "The note about the broken lock in {place} was written at the request of {person}.",
                "The missing panel was inventoried by {person} before the insurer called {other}.",
                "The person listed as custodian is {person}; the receipt stays at the offices of {org}.",
            ),
            (
                "The form with a folded corner replaces the draft printed in landscape.",
                "The slip should include the condition of the lid as well as the contents of the case.",
            ),
            (
                "The box has to be opened without cutting the label.",
                "Keep the thin copy under the protective sheet.",
                "The figures in the left margin were added later.",
                "The corner of the cover is split along its seam.",
                "The spare sleeve has a clear window.",
            ),
        ),
        "it": (
            (
                "The terminal borrowed from {org} loses contrast at an angle; {person} recorded the fault.",
                "The USB relay at {place} stays disconnected until {person} tests the override.",
                "{person} asked {other} to confirm that the recorder stops when its feeder is removed.",
                "{person} ran the diagnostic while {other} checked the meter against the panel markings.",
            ),
            (
                "Keep the release lever in its lower position while testing the new bracket.",
                "The {product} overlay reports an invalid colour depth on the second display.",
            ),
            (
                "The loose slider no longer clicks into place.",
                "A rubber insert keeps the plug from twisting.",
                "The indicator stays dim when the lid is closed.",
                "The display chart has been pinned on the corkboard.",
                "The old jack is marked with a yellow dot.",
            ),
        ),
        "minutes": (
            (
                "{person} sketched the bends of the {river} that could be seen from the ridge.",
                "The panel asked {person} whether the fence proposed by {org} would block the footpath.",
                "Following the exhibition in {place}, {person} will report on the condition of the plinth.",
                "A question from {person} about drainage prompted {other} to unroll the survey drawing.",
            ),
            (
                "Chairs for the afternoon discussion go in the {room} room.",
                "The panel agreed to circulate the maintenance figures on a loose insert.",
            ),
            (
                "The board had to be carried in sideways.",
                "The small windows were covered with plain paper.",
                "Nobody used the spare table in the passage.",
                "The rail was roped off until the inspection ended.",
                "Arrange the photographs from the top left.",
            ),
        ),
    },
}

# Les coquilles ponctuelles dans les fragments de suivi sont intentionnelles.
TRAIN_DETAILS = {
    "fr": (
        "", "La marge a été élargie pour la correction.", "Le premier lot part avec la tournée pédestre.",
        "On fera un essai dans le couloir avant ouverture.", "Gardez une version dans la sacoche.",
        "Il manque une vignette sur la dernière pièce.", "Ajouter un onglet en carton au début du dossier.",
        "Le prochain passage se fera sans chariot.", "Une première version tient sur un seul feuillet.",
        "La date libre peut être indiquée au crayon.", "Le contenu sera compté au retour.",
        "Les pièces à rendre sont dans un bac roulant.", "Une note abrégée suffit provisoirement.",
        "Prévoir un emballage séparé pour le matériel long.", "Le dossier d’origine est relié par un lacet.",
        "Le carton du dessous contient des pièces de change.", "Le jeu d’étiquettes vierges a été reprit.",
        "La boîte vide reste dans l’arrière-bureau.", "La dernière page n’a pas été perforée.",
        "Le lot de réserve arrivera après la tournée.", "Répartir les pièces avant de fermer le volet.",
        "Les éléments lourds restent au sol.", "Une version datée sera ajoutée ensuite.",
        "Les documents sont à manipuler avec des mains sèches.",
    ),
    "en": (
        "", "The first copy is on heavier paper.", "A checked copy will be left on the small trolley.",
        "The outside ring is covered with masking tape.", "Do the first count before opening the second case.",
        "Procure a longer clip for the lower bundle.", "The file has an index with two blank entries.",
        "Keep everything flat until the cover sets.", "A second key hangs next to the latch.",
        "Leave enough room to open the folio fully.", "The thin card slips under the flap.",
        "Only the page with the revision mark is needed.", "Bags can be left under the workbench.",
        "The last tray is reserved for items to return.", "Place a divider between the first two copies.",
        "The outer latch is secured from the inside.", "Use the largre shelf if the case does not fit.",
        "A pencil line marks the position of the fold.", "The third packet comes apart at the perforation.",
        "Set the bent item aside before packing the rest.", "The printed list will be filed closest to the window.",
        "A short note will be enough for the handover.", "Hold the top flap down while it dries.",
        "The tab should face away from the door.",
    ),
}
VALIDATION_DETAILS = {
    "fr": (
        "", "Le feutre effaçable était presque sec.", "La cloison est à poser derrière le présentoir.",
        "Il faut une équerre plus large pour cet angle.", "Le volet du fond a été réparé à la colle chaude.",
        "Laisser la fenêtre oscillo-battante pendant le séchage.", "Les longueurs sont admises avec une faible tolérance.",
        "Remettre le cylindre de travers dans la housse.", "La bobine doit être retourné à la main.",
        "Un disque périmé sert encore de repère.", "Le sol a été marqué d’un trait pâle.",
        "Les fiches sont passées sous un rouleau de cuir.", "Le tampon sec donne une empreinte peu visible.",
        "L’ancienne moulure doit être mise de côté.", "Le ruban de bordure n’a pas été découpé.",
        "Le rouleau est plus long que le plan de travail.", "Les housses s’ouvrent du côté du mur.",
        "Le couvercle a perdu un pied en caoutchouc.", "Le verrou se soulève avant d’être tourné.",
        "Le rideau de séparation a été décroché.",
    ),
    "en": (
        "", "The hook is shorter than shown in the sketch.", "Hold the shim under the long side.",
        "Use the wooden gauge before replacing the strip.", "The loose frame was propped against the wall.",
        "The floor slopes slightly towards the gate.", "Use a clamp while checking the second joint.",
        "The backing leaves no room for a third hinge.", "The brass mark has rubed away.",
        "A sheet of felt protects the lower edge.", "The seat was moved away from the sill.",
        "Use the folding ruler to check the opening.", "The tape is starting to lift at the seam.",
        "The inner pin needs a coat of wax.", "Move the trestle clear of the doorway.",
        "Press the fastener flat before winding the roll.", "A small wooden wedge is under the cover.",
        "The mesh has bowed near the centre.", "There is a narrow recess behind the rail.",
        "The empty crate has no handle on its short side.",
    ),
}
