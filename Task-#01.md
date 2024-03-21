# Designing Machine Learning Systems

> Tendências de hoje podem ser notícias antigas amanhã.

Esta frase, retirada do livro [Designing Machine Learning Systems](https://www.amazon.com.br/Designing-Machine-Learning-Systems-English-ebook/dp/B0B1LGL2SR), demonstra como, em um piscar de olhos, mudanças podem acontecer e afetar diretamente os costumes e a vida das pessoas, independentemente de seu ambiente, trabalho, classe social ou estado. No ambiente corporativo, nas universidades ou nos laboratórios de pesquisa, as novas tendências exigem que as situações sejam constantemente reavaliadas e adaptadas.

## A necessidade de adaptabilidade e os desafios do aprendizado de máquina

As mudanças disruptivas não se limitam aos contextos mencionados acima. Os dados necessários para o funcionamento dos modelos de aprendizado de máquina podem sofrer alterações de padrões na mesma velocidade. E aí reside a grande vantagem de se utilizar o aprendizado de máquina: soluções de aprendizado de máquina são úteis apenas se tiverem padrões que possam ser aprendidos. Não faz sentido utilizá-lo para aprender um padrão simples.

Padrões complexos, como o preço do aluguel imobiliário, preços de ações, clima, recomendação de livros, sumarização de conteúdo, reconhecimento de efeitos em fotos e sugestões de melhorias, são alguns exemplos de áreas em que o aprendizado de máquina pode ser aplicado com sucesso.

Com o sucesso do aprendizado profundo, um campo do aprendizado de máquina bastante explorado, as empresas cada vez mais têm utilizado o aprendizado de máquina como solução para os desafios do dia-a-dia.

No entanto, aplicar um algoritmo de aprendizado de máquina não é suficiente para resolver os problemas. É necessário desenhar todo o sistema para que não haja impedimentos ou bloqueios na execução desses algoritmos. O livro cita o exemplo do Google, que constatou que os usuários saem das páginas se elas demoram mais de três segundos para carregar.

**Quando usar o aprendizado de máquina?**

A resposta é simples, mas a implementação pode não ser: _quando houver um padrão que precise ser aprendido e um resultado que precisa ser previsto_.

**Mas, e se o padrão mudar?**

A solução mais simples seria codificar a regra de negócio, mas os padrões mudam constantemente e de forma rápida. É impossível prever quais regras de negócio ficarão obsoletas, o que significa que o código precisaria ser constantemente alterado para se adaptar às novas realidades.

Os dados, o principal combustível do aprendizado de máquina, geralmente estão sujos e sem um padrão claro. Em ambientes de pesquisa, os dados podem ser estáticos, não voláteis e com tamanho e variação conhecidos. No entanto, em ambientes de produção, os dados podem ser mais "nebulosos".