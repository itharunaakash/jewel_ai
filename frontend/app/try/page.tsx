"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { ArrowLeft, Upload, Download, Sparkles } from "lucide-react"
import { useRouter } from "next/navigation"

interface JewelryItem {
  id: string
  src: string
  alt: string
  title: string
}

export default function TryPage() {
  const router = useRouter()
  const [selectedImage, setSelectedImage] = useState<JewelryItem | null>(null)

  // Static jewelry images for left scroller (Reference Images from /images folder)
  const jewelryImages: JewelryItem[] = [
    { id: "1", src: "/images/person1.png", alt: "Portrait Reference 1", title: "" },
    { id: "2", src: "/images/person2.png", alt: "Portrait Reference 2", title: "" },
    { id: "3", src: "/images/person3.png", alt: "Portrait Reference 3", title: "" },
    { id: "4", src: "/images/person4.png", alt: "Portrait Reference 4", title: "" },
    { id: "5", src: "/images/person5.png", alt: "Portrait Reference 5", title: "" },
    { id: "6", src: "/images/person6.png", alt: "Portrait Reference 6", title: "" },
  ]

  // Static jewelry items for right scroller (Jewelry Collection from /jewelry folder)
  const jewelryItems: JewelryItem[] = [
    { id: "6", src: "/jewelry/elegant-diamond-ring-on-dark-background.jpg", alt: "Diamond Ring", title: "" },
    { id: "7", src: "/jewelry/gold-necklace-with-pendant-luxury-jewelry.jpg", alt: "Gold Necklace", title: "" },
    { id: "8", src: "/jewelry/pearl-earrings-elegant-white-background.jpg", alt: "Pearl Earrings", title: "" },
    { id: "9", src: "/jewelry/sapphire-bracelet-blue-gemstone-jewelry.jpg", alt: "Sapphire Bracelet", title: "" },
    { id: "10", src: "/jewelry/emerald-pendant-necklace-green-gemstone.jpg", alt: "Emerald Pendant", title: "" },
  ]

  const handleImageSelect = (item: JewelryItem) => {
    setSelectedImage(item)
  }

  const handleDownload = () => {
    if (selectedImage) {
      // In a real app, this would trigger a download
      alert(`Downloading ${selectedImage.title}`)
    }
  }

  const handleUpload = (type: "image" | "item") => {
    // In a real app, this would open a file picker
    alert(`Upload ${type} functionality would be implemented here`)
  }

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-border/60">
        <div className="flex items-center gap-4">
          <Button variant="ghost" size="sm" onClick={() => router.back()} className="gap-2">
            <ArrowLeft className="w-4 h-4" />
          </Button>
          <div className="flex items-center gap-2">
            <Sparkles className="w-6 h-6 text-primary" />
            <h1 className="text-xl font-serif font-semibold tracking-wide">VirtuOrna</h1>
          </div>
        </div>
        {/* <h2 className="text-lg font-medium">Virtual Showcase</h2> */}
      </header>

      {/* Main Content */}
      <div className="flex h-[calc(100vh-73px)]">
        {/* Left Scroller - Jewelry Images */}
        <div className="w-1/4 border-r border-border/60 flex flex-col">
          <div className="p-4 border-b border-border/60">
            <div className="flex items-center justify-between mb-2">
              <h3 className="font-medium">See Yourself in Style
              </h3>
              <Button size="sm" variant="outline" onClick={() => handleUpload("image")} className="gap-2">
                <Upload className="w-4 h-4" />
                Upload
              </Button>
            </div>
            <p className="text-sm text-muted-foreground">Select or upload a photo to experience jewellery virtually</p>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {jewelryImages.map((item) => (
              <Card
                key={item.id}
                className={`cursor-pointer transition-all duration-200 hover:shadow-md ${
                  selectedImage?.id === item.id ? "ring-2 ring-primary" : ""
                }`}
                onClick={() => handleImageSelect(item)}
              >
                <CardContent className="p-1">
                  <div className="w-full h-48 bg-muted/30 rounded-lg overflow-hidden mb-1 flex items-center justify-center">
                    <img src={item.src || "/placeholder.svg"} alt={item.alt} className="max-w-full max-h-full object-contain" />
                  </div>
                  <p className="text-sm font-medium text-center">{item.title}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>

        {/* Center Display Area */}
        <div className="flex-1 flex flex-col items-center justify-center bg-gradient-to-br from-background via-background/95 to-accent/10">
          {selectedImage ? (
            <div className="text-center max-w-lg">
              <div className="max-w-80 max-h-96 bg-card rounded-2xl shadow-lg overflow-hidden mb-6 flex items-center justify-center">
                <img
                  src={selectedImage.src || "/placeholder.svg"}
                  alt={selectedImage.alt}
                  className="max-w-full max-h-full object-contain"
                />
              </div>
              <h3 className="text-2xl font-serif font-medium mb-4">{selectedImage.title}</h3>
              <Button onClick={handleDownload} size="lg" className="gap-2">
                <Download className="w-5 h-5" />
                Download Image
              </Button>
            </div>
          ) : (
            <div className="text-center max-w-md">
              <div className="w-32 h-32 bg-muted/30 rounded-full flex items-center justify-center mx-auto mb-6">
                <Sparkles className="w-16 h-16 text-muted-foreground" />
              </div>
              <h3 className="text-xl font-serif font-medium mb-4">Select an Item</h3>
              <p className="text-muted-foreground">Choose an image or jewelry item from either side to view it here</p>
            </div>
          )}
        </div>

        {/* Right Scroller - Jewelry Items */}
        <div className="w-1/4 border-l border-border/60 flex flex-col">
          <div className="p-4 border-b border-border/60">
            <div className="flex items-center justify-between mb-2">
              <h3 className="font-medium">Try-On Collection</h3>
              <Button size="sm" variant="outline" onClick={() => handleUpload("item")} className="gap-2">
                <Upload className="w-4 h-4" />
                Upload
              </Button>
            </div>
            <p className="text-sm text-muted-foreground">Discover your next favorite piece with virtual try-on</p>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {jewelryItems.map((item) => (
              <Card
                key={item.id}
                className={`cursor-pointer transition-all duration-200 hover:shadow-md ${
                  selectedImage?.id === item.id ? "ring-2 ring-primary" : ""
                }`}
                onClick={() => handleImageSelect(item)}
              >
                <CardContent className="p-1">
                  <div className="w-full h-48 bg-muted/30 rounded-lg overflow-hidden mb-2 flex items-center justify-center">
                    <img src={item.src || "/placeholder.svg"} alt={item.alt} className="max-w-full max-h-full object-contain" />
                  </div>
                  <p className="text-sm font-medium text-center">{item.title}</p>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
