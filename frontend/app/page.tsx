"use client"

import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { useRouter } from "next/navigation"
import { ShoppingBag, Sparkles, Award, Heart, ArrowRight, Camera, Eye, Home } from "lucide-react"

export default function HomePage() {
  const router = useRouter()

  const handleTryNow = () => {
    router.push("/try")
  }

  return (
    <div className="min-h-screen bg-background">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-border/60">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-gradient-to-br from-primary/10 via-accent/15 to-primary/10 rounded-full flex items-center justify-center border border-primary/20 shadow-md">
            <Sparkles className="w-5 h-5 text-primary" />
          </div>
          <h1 className="text-xl font-serif font-semibold tracking-wide">VirtuOrna</h1>
        </div>  
      </header>

      {/* Hero Section */}
      <section className="relative min-h-[80vh] flex items-center justify-center px-6">
  {/* Gradient overlay */}
  <div className="absolute inset-0 bg-gradient-to-br from-background via-background/95 to-accent/20"></div>

  {/* Banner image with top alignment */}
  <div
    className="absolute inset-0 bg-cover bg-top bg-no-repeat"
    style={{ backgroundImage: 'url(/jewellery-banner.png)' }}
  ></div>

   {/* Content */}
   <div className="relative z-10 text-right max-w-2xl ml-auto mr-4 md:mr-8 lg:mr-12">
    <h2 className="text-3xl md:text-5xl lg:text-6xl font-serif font-light tracking-tight text-balance mb-6">
      Experience timeless
      <br />
      <span className="italic">
        elegance in a modern, interactive way
      </span>
    </h2>

    <p className="text-base md:text-lg text-muted-foreground text-pretty mb-12 leading-relaxed">
      Explore our exclusive collection of jewelry and see how each piece fits
      you in real time with our AI-powered virtual try-on.
    </p>

    <div className="flex flex-col sm:flex-row items-end justify-end gap-4">
      <Button
        onClick={handleTryNow}
        size="lg"
        className="group px-8 py-6 text-base bg-gradient-to-r from-primary to-primary/80 hover:from-primary/90 hover:to-primary/70 text-white shadow-lg hover:shadow-xl transition-all duration-300 transform hover:scale-105 border-0 font-medium tracking-wide"
      >
        Try Now
        <ArrowRight className="ml-2 h-5 w-5 transition-transform duration-300 group-hover:translate-x-1" />
      </Button>
    </div>
  </div>
</section>

      {/* Features */}
      <section className="py-20 px-6 bg-muted/30">
        <div className="max-w-6xl mx-auto">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-12">
            <div className="text-center group">
              <div className="w-20 h-20 bg-gradient-to-br from-primary/5 via-accent/10 to-primary/5 rounded-full flex items-center justify-center mx-auto mb-6 border border-primary/10 shadow-lg hover:shadow-xl transition-all duration-300 hover:scale-105 hover:border-primary/20 group-hover:bg-gradient-to-br group-hover:from-primary/10 group-hover:via-accent/15 group-hover:to-primary/10">
                <Camera className="w-9 h-9 text-primary transition-all duration-300 group-hover:scale-110 group-hover:text-primary/90" />
              </div>
              <h4 className="text-xl font-serif font-medium mb-4">Seamless Virtual Experience
              </h4>
              <p className="text-muted-foreground leading-relaxed">
              Effortlessly try necklaces, earrings, rings, and bracelets by uploading your own photo.
              </p>
            </div>

            <div className="text-center group">
              <div className="w-20 h-20 bg-gradient-to-br from-accent/8 via-primary/8 to-accent/8 rounded-full flex items-center justify-center mx-auto mb-6 border border-accent/15 shadow-lg hover:shadow-xl transition-all duration-300 hover:scale-105 hover:border-accent/25 group-hover:bg-gradient-to-br group-hover:from-accent/12 group-hover:via-primary/12 group-hover:to-accent/12">
                <Eye className="w-9 h-9 text-primary transition-all duration-300 group-hover:scale-110 group-hover:rotate-12 group-hover:text-accent-foreground" />
              </div>
              <h4 className="text-xl font-serif font-medium mb-4">Realistic Visualization
              </h4>
              <p className="text-muted-foreground leading-relaxed">
              See each piece rendered naturally on you for a true-to-life preview.
              </p>
            </div>

            <div className="text-center group">
              <div className="w-20 h-20 bg-gradient-to-br from-primary/8 via-secondary/8 to-primary/8 rounded-full flex items-center justify-center mx-auto mb-6 border border-secondary/15 shadow-lg hover:shadow-xl transition-all duration-300 hover:scale-105 hover:border-secondary/25 group-hover:bg-gradient-to-br group-hover:from-primary/12 group-hover:via-secondary/12 group-hover:to-primary/12">
                <Home className="w-9 h-9 text-primary transition-all duration-300 group-hover:scale-110 group-hover:animate-pulse group-hover:text-secondary-foreground" />
              </div>
              <h4 className="text-xl font-serif font-medium mb-4">Anywhere, Anytime</h4>
              <p className="text-muted-foreground leading-relaxed">
              Enjoy a luxury try-on experience from the comfort of your home—no appointment needed.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="py-20 px-6">
        <div className="max-w-4xl mx-auto text-center">
          <h3 className="text-3xl md:text-4xl font-serif font-light mb-6 text-balance">
            Experience luxury like never before
          </h3>
          <p className="text-lg text-muted-foreground mb-8 text-pretty max-w-2xl mx-auto">
          Interact with your favorite designs virtually, and make confident, informed choices before purchase.
          </p>
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-border/60 py-8 px-6">
        <div className="max-w-6xl mx-auto text-center text-sm text-muted-foreground">
          <p>&copy; 2025 VirtuOrna Jewellery. All rights reserved.</p>
        </div>
      </footer>
    </div>
  )
}
